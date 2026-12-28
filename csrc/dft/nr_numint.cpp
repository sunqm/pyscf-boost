#include <algorithm>
#include <cmath>
#include <cstring>
#include <omp.h>
#include <cstdint>
#include <vector>
#include <memory>
#include <immintrin.h>
#include "gaussian.h"
#include "../common/utils.h"

#ifdef __AVX512F__
#include "numint_avx512.h"
#else
#include "numint_avx2.h"
#endif

namespace DFT_SIMD {

using std::vector;
constexpr int B = DFT_PANEL_SIZE;
// Density fields per spin, matching _XC_FIELDS in numint.py.
constexpr int lda_nvars = 1;  // rho
constexpr int gga_nvars = 4;  // rho and its gradient
constexpr int mgga_nvars = 5; // rho, gradient and tau
// Four 64-point meta-GGA fields occupy 32 FP64 or 16 FP32 cache lines.
// Pad each AO by one 64-byte line so successive AOs cycle through L1
// sets instead of repeatedly hitting a few sets at the same point.
constexpr int mgga_ao_stride = 4 * B + 8;
constexpr int float_stride = 4 * B + 16;

// Size the compact AO buffers before integration. A pair can contribute
// when its two bins sum to at least bins, the smaller of dbins and vbins.
// A shell below lowest[panel] fails even with the strongest partner.
// Bin zero always means inactive. width counts AOs, not shells.
static void panel_widths(int nb, int nbas, int bins, const int *ao_loc,
                         const uint8_t *mask, int *lowest, int *width) {
#pragma omp parallel for schedule(static)
    for (int panel = 0; panel < nb; ++panel) {
        const uint8_t *shell_bins = mask + size_t(panel) * nbas;
        const int max_bin = *std::max_element(shell_bins, shell_bins + nbas);
        const int min_bin = std::max(1, bins - max_bin);
        int nao = 0;
#pragma omp simd reduction(+:nao)
        for (int shell = 0; shell < nbas; ++shell) {
            if (shell_bins[shell] >= min_bin)
                nao += ao_loc[shell + 1] - ao_loc[shell];
        }
        lowest[panel] = min_bin;
        width[panel] = nao;
    }
}

// Evaluate one panel in shell order, writing directly into descending bin
// order. Each AO's eligible partners then form a prefix of the packed panel.
static void eval_panel(int panel, bool cart, int nbas, const int *atm, const int *bas,
                       const double *env, const int *ao_loc, const double *coords,
                       const uint8_t *mask, const int *lowest, int *active_shells, int *ao_index,
                       uint8_t *ao_bins, double *ao, float *ao32, vector<double> &scratch, int nc) {
    alignas(64) double xyz[4 * B];
    const uint8_t *shell_bins = mask + size_t(panel) * nbas;
    int nshell = 0;
    int bin_offset[256] = {};

    // Count AOs in each bin while retaining shell order so consecutive
    // shells on one atom can share the same relative coordinates.
    for (int shell = 0; shell < nbas; ++shell) {
        const int bin = shell_bins[shell];
        if (bin < lowest[panel]) continue;
        active_shells[nshell++] = shell;
        bin_offset[bin] += ao_loc[shell + 1] - ao_loc[shell];
    }

    // Convert counts to starting offsets, strongest bin first. Each shell
    // advances its bin's cursor by its own AO count as it writes the panel.
    int nao = 0;
    for (int bin = 255; bin > 0; --bin) {
        const int count = bin_offset[bin];
        bin_offset[bin] = nao;
        nao += count;
    }

    // ao_index maps packed rows to global AO indices. ao holds all required
    // fields in FP64. The optional worker-local ao32 copy holds the fields
    // multiplied by D. GGA forms gradients from D times values and the FP64
    // derivatives. Meta-GGA needs all four products for tau, its fifth
    // density component.
    //
    // nc   ao layout                        ao_stride        field_stride   ao32 per AO
    // 1    [AO][point]                      B                0              B values
    // 4    [field][AO][point]               B                nao * B        B values
    // 5    [AO][field][point] + padding     mgga_ao_stride   B              float_stride
    const int ao_stride = nc == mgga_nvars ? mgga_ao_stride : B;
    const int field_stride = nc == lda_nvars ? 0 : (nc == mgga_nvars ? B : nao * B);
    int last_atom = -1;
    for (int i = 0; i < nshell; ++i) {
        const int shell = active_shells[i];
        const uint8_t bin = shell_bins[shell];
        int &offset = bin_offset[bin];
        const int first = offset;
        double *dst = ao + first * ao_stride;
        for (int j = ao_loc[shell]; j < ao_loc[shell + 1]; ++j) {
            ao_index[offset] = j;
            ao_bins[offset] = bin;
            ++offset;
        }

        // libcint BAS_SLOTS = 8, ATM_SLOTS = 6, PTR_COORD = 1.
        const int *basis = bas + 8 * shell;
        const int atom = basis[0], l = basis[1];
        const int nprim = basis[2], nctr = basis[3];
        const double *center = env + atm[6 * atom + 1];
        const double *alpha = env + basis[5], *coeff = env + basis[6];
        if (atom != last_atom) {
            last_atom = atom;
            const double *points = coords + size_t(panel) * 3 * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                double x = points[g] - center[0];
                double y = points[B + g] - center[1];
                double z = points[2 * B + g] - center[2];
                xyz[g] = x;
                xyz[B + g] = y;
                xyz[2 * B + g] = z;
                xyz[3 * B + g] = x*x + y*y + z*z;
            }
        }

        eval_ao(dst, ao_stride, field_stride, cart, l, xyz,
                alpha, coeff, nprim, nctr, scratch);
        // Convert once while this shell is hot. Both spins and both products
        // reuse the values. Only meta-GGA contracts all three derivatives.
        if (ao32) {
            const int step = nc == mgga_nvars ? float_stride : B;
            for (int r = first; r < offset; ++r) {
                const double *src = ao + size_t(r) * ao_stride;
                float *dst32 = ao32 + size_t(r) * step;
#pragma omp simd
                for (int g = 0; g < (nc == mgga_nvars ? 4 * B : B); ++g) dst32[g] = src[g];
            }
        }
    }
}

// Shell maxima of a Hermitian real density. Inspect just the lower
// triangle of shell blocks, including the complete diagonal blocks.
static void shell_bounds(int nbas, const int *ao_loc, const double *dm, double *out) {
    const int nao = ao_loc[nbas];
#pragma omp parallel for schedule(static, 4)
    for (int i = 0; i < nbas; ++i) {
        for (int j = 0; j <= i; ++j) {
            double max_val = 0.0;
            for (int a = ao_loc[i]; a < ao_loc[i + 1]; ++a) {
                for (int b = ao_loc[j]; b < ao_loc[j + 1]; ++b) {
                    max_val = std::max(max_val, std::abs(dm[size_t(a) * nao + b]));
                }
            }
            out[size_t(i) * nbas + j] = out[size_t(j) * nbas + i] = max_val;
        }
    }
}

// Apply the shell-pair mask once per density instead of once per panel.
static void mask_dm(int nbas, const int *ao_loc, const uint8_t *pairs,
                    const double *dm, double *out) {
    const int nao = ao_loc[nbas];
#pragma omp parallel for schedule(static)
    for (int i = 0; i < nbas; ++i) {
        const uint8_t *keep = pairs + size_t(i) * nbas;
        // Adjacent shells commonly have the same overlap decision.
        // Copy or clear a whole contiguous run for every AO on the bra.
        for (int k = 0; k < nbas; ) {
            const int begin = k;
            while (++k < nbas && keep[k] == keep[begin]) {}
            const int len = ao_loc[k] - ao_loc[begin];
            for (int j = ao_loc[i]; j < ao_loc[i + 1]; ++j) {
                const size_t off = size_t(j) * nao + ao_loc[begin];
                if (keep[begin]) std::copy_n(dm + off, len, out + off);
                else std::fill_n(out + off, len, 0.0);
            }
        }
    }
}

// Sum absolute shell-block maxima per atom as a proxy for local density
// strength. The cubic factor tightens screening for weak fragments where
// cancellation can make small coefficients important. If any spin has an
// atom below 1% of its strongest atom, use cutoff^2 and flag the entire
// call to disable coefficient trimming, pointwise CS screening and FP32.
static double screen_density(int ns, int nbas, const int *bas, const int *ao_loc,
                             const double *dm, const double *overlap, double cutoff,
                             double *screened,
                             double &max_dm, bool &imbalanced) {
    const size_t matrix_size = size_t(ao_loc[nbas]) * ao_loc[nbas];
    const size_t npairs = size_t(nbas) * nbas;
    std::unique_ptr<double[]> bounds(new double[ns * npairs]);
    // Shells are ordered by atom. Include gaps in the atom indices.
    vector<double> populations(bas[8 * (nbas - 1)] + 1);
    double weakest = 1.0;
    max_dm = 1.0;
    imbalanced = false;
    for (int spin = 0; spin < ns; ++spin) {
        double *bound = bounds.get() + spin * npairs;
        shell_bounds(nbas, ao_loc, dm + spin * matrix_size, bound);
        std::fill(populations.begin(), populations.end(), 0.);
        for (int i = 0; i < nbas; ++i) {
            const double *row = bound + size_t(i) * nbas;
            double sum = 0.0;
            for (int j = 0; j < nbas; ++j) {
                sum += row[j];
                max_dm = std::max(max_dm, row[j]);
            }
            populations[bas[8 * i]] += sum;
        }
        auto range = std::minmax_element(populations.begin(), populations.end());
        weakest = std::min(weakest, *range.first);
        if (*range.first < .01 * *range.second) imbalanced = true;
    }
    double dcut = cutoff * std::max(cutoff, weakest * weakest * weakest);
    if (imbalanced) dcut = std::min(dcut, cutoff * cutoff);

    vector<uint8_t> keep(npairs);
    for (int spin = 0; spin < ns; ++spin) {
        const double *bound = bounds.get() + spin * npairs;
        for (size_t i = 0; i < npairs; ++i)
            keep[i] = overlap[i] * bound[i] > dcut;
        mask_dm(nbas, ao_loc, keep.data(), dm + spin * matrix_size, screened + spin * matrix_size);
    }
    return dcut;
}

// Parallel-zero only the vpairs-eligible lower triangle of vs before chunk
// accumulation. The caller passes uninitialized memory (np.empty) to avoid a
// single-threaded full-matrix zero pass; ineligible blocks and the upper
// triangle are populated or zeroed once in finish_v.
static void zero_lower_v(int ns, int nbas, const int *ao_loc, const uint8_t *vpairs, double *vs) {
    const size_t nao = ao_loc[nbas];
    const size_t matrix_size = nao * nao;
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < nbas; ++i) {
        const uint8_t *vp_row = vpairs + size_t(i) * nbas;
        for (int j = 0; j <= i; ) {
            if (!vp_row[j]) {
                ++j;
                continue;
            }
            const int begin = j;
            while (++j <= i && vp_row[j]) {}
            const int col0 = ao_loc[begin];
            const int col_lim = ao_loc[j];
            for (int spin = 0; spin < ns; ++spin) {
                double *v_spin = vs + spin * matrix_size;
                for (int a = ao_loc[i]; a < ao_loc[i + 1]; ++a) {
                    std::fill(v_spin + size_t(a) * nao + col0,
                              v_spin + size_t(a) * nao + std::min(a + 1, col_lim), 0.0);
                }
            }
        }
    }
}

// Finalize vs and maintain the incremental XC history cache_v in one parallel
// pass over lower-triangle shell blocks.
//
// Only vpairs-eligible lower entries of the dense cache_v are valid
// (21-28% of nao^2 on large sparse molecules). Add the incremental
// matrix to those entries before mirroring the full result into vs.
// This saves separate Python addition and copy passes. Ineligible
// blocks need zeroing here because chunk flushes never touch them.
static void finish_v(int ns, int nbas, const int *ao_loc, const uint8_t *vpairs,
                     double *vs, double *cache_v, bool add_prev) {
    const size_t nao = ao_loc[nbas];
    const size_t matrix_size = nao * nao;
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < nbas; ++i) {
        const uint8_t *vp_row = vpairs + size_t(i) * nbas;
        for (int spin = 0; spin < ns; ++spin) {
            double *v = vs + spin * matrix_size;
            double *cv = cache_v + spin * matrix_size;
            for (int j = 0; j <= i; ++j) {
                const bool keep = vp_row[j];
                for (int a = ao_loc[i]; a < ao_loc[i + 1]; ++a) {
                    const int b_end = std::min(a, ao_loc[j + 1]);
                    double *v_row = v + size_t(a) * nao;
                    if (keep) {
                        double *cv_row = cv + size_t(a) * nao;
                        if (add_prev) {
                            for (int b = ao_loc[j]; b < b_end; ++b) {
                                const double val = v_row[b] + cv_row[b];
                                v_row[b] = v[size_t(b) * nao + a] = cv_row[b] = val;
                            }
                            if (i == j) {
                                const double val = v_row[a] + cv_row[a];
                                v_row[a] = cv_row[a] = val;
                            }
                        } else {
                            for (int b = ao_loc[j]; b < b_end; ++b) {
                                const double val = v_row[b];
                                v[size_t(b) * nao + a] = cv_row[b] = val;
                            }
                            if (i == j) cv_row[a] = v_row[a];
                        }
                    } else {
                        for (int b = ao_loc[j]; b < b_end; ++b)
                            v_row[b] = v[size_t(b) * nao + a] = 0.0;
                        if (i == j) v_row[a] = 0.0;
                    }
                }
            }
        }
    }
}

// Let LibXC handle its density floors for the whole panel if any spin
// density is <= 1e-8 or the minority spin is below 1e-4 of the majority.
static bool use_local_gga(const double *rho, int ns) {
    for (int i = 0; i < B * ns; ++i)
        if (rho[i] <= 1e-8) return false;
    if (ns == 2) {
        for (int i = 0; i < B; ++i) {
            const double a = rho[2*i], b = rho[2*i+1];
            if (a < 1e-4 * b || b < 1e-4 * a) return false;
        }
    }
    return true;
}

// Keep spin-interleaved LibXC inputs, component outputs and the
// derivative chain rule in worker-local storage.
static void eval_weights(LocalXC local_xc, LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc,
                         const int *nvar, const double *fac, int ns, int nc, int size,
                         const double *rho, const double *weights, double *exc, double *wv) {
    alignas(64) double density[2 * B], sigma[3 * B], tau[2 * B], lapl[2 * B];
    const int nsigma = (ns == 1) ? 1 : 3;
    for (int s = 0; s < ns; ++s) {
        const double *rho_s = rho + s * nc * B;
        for (int g = 0; g < B; ++g) {
            density[g * ns + s] = rho_s[g];
            if (nc == lda_nvars) continue;
            const double gx = rho_s[B + g];
            const double gy = rho_s[2 * B + g];
            const double gz = rho_s[3 * B + g];
            sigma[g * nsigma + 2 * s] = gx * gx + gy * gy + gz * gz;
            if (nc == mgga_nvars) tau[g * ns + s] = rho_s[4 * B + g];
        }
    }
    if (nc != lda_nvars && ns == 2) {
        const double *rho_a = rho;
        const double *rho_b = rho + nc * B;
        for (int g = 0; g < B; ++g) {
            sigma[3 * g + 1] = rho_a[B + g] * rho_b[B + g]
                             + rho_a[2 * B + g] * rho_b[2 * B + g]
                             + rho_a[3 * B + g] * rho_b[3 * B + g];
        }
    }

    // Each block interleaves spin components within a point. The largest
    // result (UKS meta-GGA) needs 1 + 2 + 3 + 2 doubles per point.
    // exc is per electron. The other blocks differentiate rho_total * exc.
    //
    // Block      exc   vrho    vsigma      vtau (meta-GGA)
    // RKS        1     1       1           1
    // UKS        1     a,b     aa,ab,bb    a,b
    alignas(64) double raw[8 * B] = {}, buf[8 * B];
    // A declined panel uses LibXC for all its components.
    if (local_xc == LocalXC::R2SCAN) {
        if (r2scan(B, density, sigma, tau, raw, ns)) nfn = 0;
    } else if (local_xc == LocalXC::WB97MV) {
        if (wb97mv(B, density, sigma, tau, raw, ns)) nfn = 0;
    } else if (local_xc != LocalXC::LibXC && use_local_gga(density, ns)) {
        if (local_xc == LocalXC::B3LYP || local_xc == LocalXC::CAMB3LYP)
            b3lyp(B, local_xc, density, sigma, raw, ns);
        else if (local_xc == LocalXC::WB97X || local_xc == LocalXC::WB97XD || local_xc == LocalXC::WB97XV)
            wb97x(B, local_xc, density, sigma, raw, ns);
        else
            pbe(B, local_xc == LocalXC::PBE0 ? 0.75 : 1.0, density, sigma, raw, ns);
        nfn = 0;
    }
    for (int i = 0; i < nfn; ++i) {
        double *vrho = buf + B;
        double *vsigma = vrho + ns * B;
        double *vtau = vsigma + nsigma * B;
        if (nvar[i] == mgga_nvars) {
            mgga(xc[i], B, density, sigma, density, tau, buf, vrho, vsigma, lapl, vtau);
        } else if (nvar[i] == gga_nvars) {
            gga(xc[i], B, density, sigma, buf, vrho, vsigma);
        } else {
            lda(xc[i], B, density, buf, vrho);
        }
        const int nfields = 1 + ns + (nvar[i] >= gga_nvars ? nsigma : 0)
                                  + (nvar[i] == mgga_nvars ? ns : 0);
        for (int j = 0; j < nfields * B; ++j) raw[j] += fac[i] * buf[j];
    }

    // XC sees a full panel of valid coordinates, including repeated tail
    // points. Only size lanes have quadrature weights. The caller zeroes
    // wv so the other lanes contribute nothing to the matrix contraction.
    std::copy_n(raw, size, exc);
    const double *vrho = raw + B;
    const double *vsigma = vrho + ns * B;
    const double *vtau = vsigma + nsigma * B;
    for (int s = 0; s < ns; ++s) {
        double *out = wv + s * nc * B;
        const double *rho_s = rho + s * nc * B;
        const double *rho_other = rho + (1 - s) * nc * B;
        for (int g = 0; g < size; ++g) {
            const double wg = weights[g];
            out[g] = wg * vrho[g * ns + s];
            if (nc == lda_nvars) continue;
            // Differentiating grad_s . grad_s gives 2*grad_s. The mixed
            // invariant grad_a . grad_b contributes the opposite gradient once.
            const double vs_same = 2.0 * vsigma[g * nsigma + 2 * s];
            for (int c = 1; c <= 3; ++c) {
                double grad = vs_same * rho_s[c * B + g];
                if (ns == 2) grad += vsigma[3 * g + 1] * rho_other[c * B + g];
                out[c * B + g] = wg * grad;
            }
            if (nc == mgga_nvars) out[4 * B + g] = wg * vtau[g * ns + s];
        }
    }
}

// Each update broadcasts a scalar from b across contiguous lanes of a.
// The same register tile serves two products by changing what a lane means.
//
// Product            Lane          Output column    Reduction (depth)
// density_product    grid point    output AO        partner AOs
// matrix_tile        bra AO        ket AO           fields * B points
constexpr int mr = rows * lanes;
// Pointwise Cauchy-Schwarz (CS) screening needs a norm pass and sort.
// The measured savings (13-39% fewer contractions) favor wide bras or
// small weighted XC updates. GGA also writes h_all.
//
// Radial bra width              Run CS and consider FP32 matrix tiles
// <= cs_floor                   never
// > cs_floor and <= cs_min_bra  only if mag < 1e-2
// > cs_min_bra                  always
//
// scale == 0 disables CS in all cases. Paired UKS uses the larger
// width and smaller mag. mag measures absolute weighted derivatives,
// using their differences for incremental matrix updates. Each gradient
// term occurs twice by symmetry and tau contributes 3 directions at
// half weight each, giving the factors 2 and 1.5.
constexpr int cs_floor = lanes == 8 ? 48 : 16;

// Accumulate only after the contraction so FP32 products are widened
// before addition and earlier FP64 contributions retain their precision.
template<bool add>
static inline void store_result(double *dst, Vec x) {
    if constexpr (add) x += loadv(dst);
    storev(dst, x);
}

template<bool add>
static inline void store_result(double *dst, Vecf x) {
    store_wide<add>(dst, x);
}

// GGA packs D_ij once. The direct product initializes T_i with D_ij * AO_j.
// reflect reads that block transposed to add D_ij^T * AO_i to earlier
// rows T_j. The separate add flag accumulates a split density product
// without changing the indexing of D.
template <bool reflect = false, int nr = rows, int nc = cols, bool add = false, class T>
__attribute__((always_inline)) static inline void contract_tile(
        int depth, const T *__restrict__ a, int lda,
        const T *__restrict__ b, int ldb, double *__restrict__ v, int ldv,
        int vector_stride = sizeof(Vec) / sizeof(T)) {
    using V = decltype(loadv(a));
    constexpr int width = sizeof(V)/sizeof(T);
    V sum[nc][nr] = {};
#pragma GCC unroll 2
    for (int k = 0; k < depth; ++k) {
        V x[nr];
#pragma GCC unroll 4
        for (int j = 0; j < nr; ++j) x[j] = loadv(a + size_t(k) * lda + vector_stride * j);
#pragma GCC unroll 12
        for (int i = 0; i < nc; ++i) {
            const T y = b[reflect ? k * ldb + i : i * ldb + k];
#pragma GCC unroll 4
            for (int j = 0; j < nr; ++j) sum[i][j] += x[j] * y;
        }
    }
#pragma GCC unroll 12
    for (int i = 0; i < nc; ++i) {
#pragma GCC unroll 4
        for (int j = 0; j < nr; ++j)
            store_result<reflect || add>(v + i * ldv + j * width, sum[i][j]);
    }
}

template <int depth>
__attribute__((noinline)) static void matrix_tile(const double *a, int lda, const double *b,
                                                  double *v, int ldv, int left) {
    if (left <= lanes)
        contract_tile<false, 1>(depth, a, lda, b, depth, v, ldv);
    else
        contract_tile(depth, a, lda, b, depth, v, ldv);
}

static inline void transpose_8x8_ps(__m256 r0, __m256 r1, __m256 r2, __m256 r3,
                                    __m256 r4, __m256 r5, __m256 r6, __m256 r7,
                                    float *dst, int ld) {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xee);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xee);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xee);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xee);
    _mm256_storeu_ps(dst + 0 * ld, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * ld, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * ld, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * ld, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * ld, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * ld, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * ld, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * ld, _mm256_permute2f128_ps(s3, s7, 0x31));
}

static inline __m256 load8(const float *p) { return _mm256_loadu_ps(p); }
static inline __m256 load8(const double *p) {
    const __m128 lo = _mm256_cvtpd_ps(_mm256_loadu_pd(p));
    const __m128 hi = _mm256_cvtpd_ps(_mm256_loadu_pd(p + 4));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

template<class T>
static void transpose_f32(int n, int m, const T *src, float *dst, int ld,
                          int pitch=B, const int *perm=nullptr) {
    for (int j = 0; j < n; j += 8) {
        const T *col[8];
        for (int r = 0; r < 8; ++r) {
            const int idx = std::min(j + r, n - 1);
            col[r] = src + size_t(perm ? perm[idx] : idx) * pitch;
        }
        for (int i = 0; i < m; i += 8) {
            transpose_8x8_ps(
                load8(col[0] + i), load8(col[1] + i),
                load8(col[2] + i), load8(col[3] + i),
                load8(col[4] + i), load8(col[5] + i),
                load8(col[6] + i), load8(col[7] + i),
                dst + i * ld + j, ld);
        }
    }
}

// Each Cauchy-Schwarz score is a squared norm including the actual XC
// weights (their difference on updates). Bins are capped by AO screening,
// so retain the largest score in each bin and all weaker bins. Then the
// first row and column bound every product in a rectangular tile.
struct MatrixPrecision {
    float *packed;
    double limit;
    double bound[256];
    int *splits;
    int strong = 0, weak = 0;

    void prepare(int max_bin) {
        for (int b = 2; b <= max_bin; ++b)
            bound[b] = std::max(bound[b], bound[b-1]);
    }

    // For each ket strip starting at i, the active bra range [0,k)
    // splits into FP64 [0,splits[i]) and FP32 [splits[i],k). Weaker
    // kets can only move the split left. Both transposes use absolute
    // bra indices, so strong and weak are prefix lengths that can
    // overlap. Without CS scores (packed == nullptr), stay in FP64.
    void plan(const uint8_t *bins, int cutoff, int n, int width, int step) {
        if (!packed) {
            strong = width;
            return;
        }
        int split = (width + mr - 1) / mr * mr;
        int end = width;
        int64_t work = 0;
        for (int i = 0; i < n; i += step) {
            if (i >= width)
                while (end && bins[end-1] + bins[i] < cutoff) --end;
            const int k = std::min(end, i + step);
            while (split && bound[bins[i]] * bound[bins[split-mr]] <= limit)
                split -= mr;
            splits[i] = std::min(k, split);
            strong = std::max(strong, splits[i]);
            if (split < k) {
                weak = std::max(weak, k);
                work += k - split;
            }
        }
        // The extra FP32 transpose covers weak rows. Require at least
        // two uses per row on average across strips to pay for it.
        // An all-FP32 panel needs only one transpose.
        if (strong && work < 2 * weak) {
            weak = 0;
            strong = width;
        }
    }

    int split(int i, int k) const { return weak ? splits[i] : k; }
};

template<int depth>
static void matrix_product(const double *bra, const double *w, double *v, int ld, int k,
                           int split, const float *packed, float *ket) {
    for (int j = 0; j < split; j += mr)
        matrix_tile<depth>(bra + j*depth, mr, w, v + j, ld, split - j);
    if (split == k) return;
    // Only a mixed strip needs both representations of the weighted ket.
    if (split) {
#pragma omp simd
        for (int h = 0; h < cols*depth; ++h) ket[h] = w[h];
    }
    int j = split;
    // Two adjacent FP32 tiles share a ket broadcast.
    for (; j + mr < k; j += 2*mr)
        contract_tile<false, 2>(depth, packed + j*depth, mr, ket, depth, v + j, ld, mr*depth);
    if (j < k)
        contract_tile<false, 1>(depth, packed + j*depth, mr, ket, depth, v + j, ld);
}

static void pack_bra(const MatrixPrecision &mp, int nc, int depth, const int *perm,
                     const double *ao, const float *ao32, double *bra, const double *h = nullptr) {
    const int fields = nc == mgga_nvars ? 4 * B : B;
    const int pitch = nc == mgga_nvars ? mgga_ao_stride : B;
    for (int j = 0; j < mp.strong; j += mr) {
        const int n = std::min(mr, mp.strong - j);
        transpose_ao(n, fields, perm ? ao : ao + j * pitch, bra + j * depth,
                     mr, pitch, perm ? perm + j : nullptr);
        if (h) transpose_ao(n, B, h, bra + j * depth + mr * B, mr, B, perm + j);
    }
    for (int j = 0; j < mp.weak; j += mr) {
        const int n = std::min(mr, mp.weak - j);
        transpose_f32(n, fields, ao32, mp.packed + j * depth, mr,
                      nc == mgga_nvars ? float_stride : B, perm + j);
        if (h) transpose_f32(n, B, h, mp.packed + j * depth + mr * B, mr, B, perm + j);
    }
}

static inline int padded_cols(int n) {
    return (n + cols - 1) / cols * cols;
}

// Density contraction T[i,g] = sum_j D[i,j] * AO[j,g] for one spin and field.
// A panel holds B = 64 grid points g (the last may be partial) and n active
// AOs sorted by decreasing screening bin. A band packs consecutive output
// rows i of D together. Its depth k counts screened partner AOs j in [0,k).
// A tile computes six output columns (spin, i) with SIMD across points g.
// GGA packs 24 rows per spin in four tiles and reuses the off-diagonal
// coefficients for the reflected product, interchanging i and j. LDA and
// meta-GGA pack one tile per band, six RKS rows or three rows per UKS spin.
constexpr int density_cols = 6;
constexpr int dm_rows = lanes / 2;
constexpr int density_band = 24;
static_assert(density_band % density_cols == 0); // Only the last band needs edge padding.

static inline int padded_d(int n) {
    return (n + density_cols - 1) / density_cols * density_cols;
}

template <int m, bool reflect = false, bool add = false, class T>
__attribute__((always_inline)) static inline void density_product(
        int k, const T *a, const T *d, int ldd, double *out) {
    constexpr int lda = m == B ? B : (sizeof(T) == 4 ? float_stride : mgga_ao_stride);
    constexpr int step = dm_rows * sizeof(Vec) / sizeof(T);
    for (int g = 0; g < m; g += step) {
        contract_tile<reflect, dm_rows, density_cols, add>(k, a + g, lda, d, ldd, out + g, m);
    }
}

// Sorted bins give a staircase of admissible pairs. Shrink j until ao_bins[j - 1]
// pairs with ao_bins[row] at or above the pair-bin cutoff.
static inline int shrink_limit(const uint8_t *ao_bins, int bins, int row, int j) {
    const int need = bins - ao_bins[row];
    while (j > 0 && ao_bins[j - 1] < need) --j;
    return j;
}

static inline void store_pair(double *dst, __m128d x) { _mm_storeu_pd(dst, x); }
static inline void store_pair(float *dst, __m128d x) {
    const __m128 pair = _mm_cvtpd_ps(x);
    std::memcpy(dst, &pair, 2 * sizeof(float));
}

// Pack a horizontal band [i0, i0 + width) of the density matrix into tile,
// trimming negligible coefficients and halving the diagonal block
// for LDA and meta-GGA. Returns the maximum active column extent across the band.
template<class T>
static int pack_density_band(int i0, int width, int ld, int &end, int before,
                             int nc, int group, int nao, int bins,
                             const double *threshold, const int *ao_index,
                             const uint8_t *ao_bins, const double *dm, T *tile) {
    int max_extent = 0;
    for (int u = 0; u < group; ++u) {
        int extent = 0;
        end = before;
        const double *dm_u = dm + size_t(u) * nao * nao;
        auto row_end = [&](int row_idx, const double *row) {
            end = shrink_limit(ao_bins, bins, row_idx, end);
            int stop = std::min(end, ld);
            while (stop > extent &&
                   std::abs(row[ao_index[stop - 1]]) <
                   threshold[ao_bins[row_idx] + ao_bins[stop - 1]]) {
                --stop;
            }
            extent = std::max(extent, stop);
            return stop;
        };

        for (int i = i0; i < i0 + width; ++i) {
            const double *row = dm_u + size_t(ao_index[i]) * nao;
            const int stop = row_end(i, row);
            T *dst = tile + (u * width + i - i0) * ld;
            const int mid = (nc == gga_nvars) ? stop : std::min(i0, stop);
            // Pair independent indexed loads into contiguous stores.
            int j = 0;
            if (nc == gga_nvars && i + 1 < i0 + width) {
                // Reuse the index loads across adjacent rows.
                ++i;
                const double *other = dm_u + size_t(ao_index[i]) * nao;
                const int second = row_end(i, other);
                const int common = std::min(stop, second);
                for (; j + 1 < common; j += 2) {
                    const int x = ao_index[j], y = ao_index[j + 1];
                    store_pair(dst + j, _mm_set_pd(row[y], row[x]));
                    store_pair(dst + ld + j, _mm_set_pd(other[y], other[x]));
                }
                for (int h = j; h < second; ++h) dst[ld + h] = other[ao_index[h]];
                std::fill(dst + ld + second, dst + 2 * ld, 0.0);
            }
            for (; j + 3 < mid; j += 4) {
                store_pair(dst + j, _mm_set_pd(row[ao_index[j + 1]], row[ao_index[j]]));
                store_pair(dst + j + 2, _mm_set_pd(row[ao_index[j + 3]], row[ao_index[j + 2]]));
            }
            for (; j < mid; ++j) dst[j] = row[ao_index[j]];
            for (int h = mid; h < stop; ++h) dst[h] = 0.5 * row[ao_index[h]];
            std::fill(dst + stop, dst + ld, 0.0);
        }
        max_extent = std::max(max_extent, extent);
    }
    return max_extent;
}

// Grids.build reserves _ao_norms. On first use, panel_norms caches AO
// magnitudes so later SCF iterations can change D without rescanning
// the panel. Both spins share one a_i per AO, the maximum absolute
// component over all points and fields (including gradients if used).
//
// Panel record   band                       tail
// 0              cached AO count n          field count (LDA 1, GGA/meta-GGA 4)
// 1 + q          sum a_i^2 over group q     sum a_i^2 over [3*q,n)
//
// Group q starts at 3*q and contains up to three AOs. Three divides
// every band width (3, 6 or 24), so two floats cover three AOs.
// With fixed grid bins, screening changes only the length of the
// sorted prefix. Recompute from the first affected group, including
// a partial group at the boundary, and refresh all suffix sums.
struct AONorm { float band, tail; };

static const AONorm *panel_norms(AONorm *record, int n, const double *ao, int nc) {
    float &cached_nao = record->band;
    float &cached_fields = record->tail;
    AONorm *p = record + 1;
    // A grid may be reused across LDA and gradient-dependent functionals.
    const int fields = nc == lda_nvars ? 1 : 4;
    if (cached_fields != fields) {
        cached_nao = 0;
        cached_fields = fields;
    }
    if (cached_nao == n) return p;
    const int first = std::min(int(cached_nao), n) / 3;
    cached_nao = n;
    double tail = 0;
    for (int j = (n - 1) / 3; j >= 0; --j) {
        if (j >= first) {
            double a = 0;
            for (int i = j * 3; i < std::min(n, 3*j + 3); ++i) {
                const double *row = ao + size_t(i) * (nc == mgga_nvars ? mgga_ao_stride : B);
                double mx = 0;
                const int stride = nc == gga_nvars ? n * B : B;
                if (nc == lda_nvars) {
#pragma omp simd reduction(max:mx)
                    for (int g = 0; g < B; ++g) mx = std::max(mx, std::abs(row[g]));
                } else {
#pragma omp simd reduction(max:mx)
                    for (int g = 0; g < B; ++g) {
                        double a0 = std::max(std::abs(row[g]), std::abs(row[stride + g]));
                        double a1 = std::max(std::abs(row[2*stride + g]), std::abs(row[3*stride + g]));
                        mx = std::max(mx, std::max(a0, a1));
                    }
                }
                a += mx * mx;
            }
            p[j].band = a;
        }
        tail += p[j].band;
        p[j].tail = tail;
    }
    return p;
}

// Return the number of partners to contract in FP64 before coefficient
// trimming. Zero means the whole band qualifies for FP32. GGA reuses the
// same packed D in both directions, so it needs one precision per band.
// LDA and meta-GGA can instead split at a multiple of density_cols = 6 partners.
// The cached suffix [j,n) covers all active partners from j onward.
// After packing, the caller rechecks that a mixed suffix still has at
// least 4*lanes partners to amortize the second product and FP64 update.
static int split_depth(const AONorm *ao_norms, int band_start, int band_width,
                       int n_partners, double max_dm_row_norm2, double fp32_limit, int density_components) {
    double band_norm2 = 0;
    for (int row = 0; row < band_width; row += 3)
        band_norm2 += ao_norms[(band_start + row)/3].band;
    const double scale2 = band_norm2 * max_dm_row_norm2;
    if (scale2 * ao_norms[0].tail <= fp32_limit) return 0;
    if (density_components == gga_nvars) return n_partners;

    // Find the first eligible FP32 suffix. Each six-partner block spans
    // two cached groups of three AOs.
    constexpr int min_fp32_partners = 4 * lanes;
    int lo_block = 0, hi_block = (n_partners - min_fp32_partners) / density_cols;
    if (hi_block <= 0 || scale2 * ao_norms[2*hi_block].tail > fp32_limit) return n_partners;
    while (lo_block + 1 < hi_block) {
        int mid_block = (lo_block + hi_block) / 2;
        if (scale2 * ao_norms[2*mid_block].tail <= fp32_limit) hi_block = mid_block;
        else lo_block = mid_block;
    }
    return density_cols * hi_block;
}

// Use one packed band in both directions. Widen before adding a reflected
// product to the double-precision sums of earlier bands.
template<class T>
static void gga_product(int i0, int width, int k, int ld, int bins, const uint8_t *ao_bins,
                        const T *ao, const T *tile, double *tmp) {
    int depth = k;
    for (int i = 0; i < width; i += density_cols) {
        // Later tiles cannot extend beyond their strongest row.
        depth = shrink_limit(ao_bins, bins, i0 + i, depth);
        density_product<B>(depth, ao, tile + i * ld, ld, tmp + (i0 + i) * B);
    }
    const int left = std::min(i0, k);
    int last = i0 + width;
    for (int j = 0; j < left; j += density_cols) {
        // A preceding AO can meet only a prefix of this band.
        last = shrink_limit(ao_bins, bins, j, last);
        density_product<B, true>(last - i0, ao + i0 * B, tile + j, ld, tmp + j * B);
    }
}

// Form rho and, when requested, its gradient and tau. GGA handles one spin
// at a time. LDA and meta-GGA reduce both spins in the same density tile.
__attribute__((noinline)) static void eval_panel_density(int n, int nc, int group, int nao, int bins,
                               const double *threshold, const int *ao_index,
                               const uint8_t *ao_bins, const double *ao, const double *dm,
                               double *rho_out, vector<double> &work,
                               const AONorm *norms, double limit, const double *dm_norm,
                               const float *ao32, float *packed) {
    constexpr int fields = 4 * B;
    const int stride = n * B;
    const int count = (nc == mgga_nvars) ? 4 : 1;
    const int band = (nc == gga_nvars) ? density_band : density_cols / group;
    const size_t tile_size = size_t(band) * padded_d(n) * group;
    const int step = (nc == gga_nvars ? padded_d(n) : group * band) * B;
    if (work.size() < tile_size + size_t(count) * step + 16)
        work.resize(tile_size + size_t(count) * step + 16);
    double *tile = align64(work.data());
    double *tmp = align64(tile + tile_size);

    int end = n;
    int used = 0;
    for (int i0 = 0; i0 < n; i0 += band) {
        const int width = std::min(band, n - i0);
        // Sorted labels only shorten the partner prefix across bands.
        int before = end;
        int ld;
        if constexpr (clip_to_diagonal_first) {
            // Keep a valid stride even for an empty prefix.
            ld = std::max(1, shrink_limit(ao_bins, bins, i0, std::min(end, i0 + width)));
        } else {
            before = shrink_limit(ao_bins, bins, i0, end);
            if (!before) break;
            ld = std::min(before, i0 + width);
        }
        if (nc == gga_nvars && ld < i0) ld = padded_d(ld);

        // Decide before packing so fully weak bands never need a double
        // temporary. Trimming may shorten the partner prefix below ld.
        int split = ld;
        if (norms) {
            double d = 0;
            for (int i = 0; i < width; ++i) d = std::max(d, dm_norm[ao_index[i0 + i]]);
            split = split_depth(norms, i0, width, ld, d, limit, nc);
        }
        if (nc == mgga_nvars && split < ld) {
            // Small rho or tau can amplify rounding in meta-GGA derivatives.
            // The empirical 1e-5 test uses partial sums (rho still carries
            // a factor of 1/2). One low lane in either spin keeps the band
            // in FP64, including the first band whose sums start at zero.
            for (int s = 0; s < group; ++s) {
                const double *r = rho_out + s * 5 * B;
                double low = 1;
#pragma omp simd reduction(min:low)
                for (int g = 0; g < B; ++g)
                    low = std::min(low, std::min(r[g], r[4*B+g]));
                if (low < 1e-5) split = ld;
            }
        }
        auto pack = [&](auto *dst) {
            int k = pack_density_band(i0, width, ld, end, before, nc, group, nao, bins,
                                      threshold, ao_index, ao_bins, dm, dst);
            if (width < band)
                std::fill(dst + width * group * ld, dst + padded_d(width * group) * ld, 0);
            return k;
        };
        const int k = split ? pack(tile) : pack(packed);
        if (!k) {
            // Reflected GGA terms from later bands still add into tmp.
            if (nc == gga_nvars) std::fill_n(tmp + i0 * B, width * B, 0.0);
            continue;
        }

        if (nc != gga_nvars) {
            // L + L^T = D. Half-weight diagonal blocks yield half of rho
            // and grad rho but exactly tau, which already includes 1/2.
            if (split && k - split < 4 * lanes) split = k;
            if (split) {
                if (nc == lda_nvars) density_product<B>(split, ao, tile, ld, tmp);
                else density_product<fields>(split, ao, tile, ld, tmp);
            }
            if (!split) {
                if (nc == lda_nvars) density_product<B>(k, ao32, packed, ld, tmp);
                else density_product<fields>(k, ao32, packed, ld, tmp);
            } else if (split < k) {
                const int tail = k - split;
                for (int i = 0; i < density_cols; ++i)
                    std::copy_n(tile + i * ld + split, tail, packed + i * tail);
                if (nc == lda_nvars) density_product<B, false, true>(tail, ao32 + split * B, packed, tail, tmp);
                else density_product<fields, false, true>(tail, ao32 + split * float_stride, packed, tail, tmp);
            }
            if (nc == lda_nvars) {
                // Restore the reflected half once per panel below.
                for (int u = 0; u < group; ++u) {
                    for (int i = 0; i < width; ++i) {
                        const double *a = ao + (i0 + i) * B;
                        const double *t = tmp + (u * width + i) * B;
#pragma omp simd
                        for (int g = 0; g < B; ++g)
                            rho_out[u * B + g] += a[g] * t[g];
                    }
                }
                continue;
            }
            for (int u = 0; u < group; ++u) {
                double *out = rho_out + u * nc * B;
                for (int g = 0; g < B; g += lanes) {
                    Vec v[5];
                    for (int c = 0; c < 5; ++c) v[c] = loadv(out + c * B + g);
                    for (int i = 0; i < width; ++i) {
                        const int h = (i0 + i) * mgga_ao_stride + g;
                        const int t = (u * width + i) * fields + g;
                        const Vec x = loadv(tmp + t);
                        const Vec y = loadv(ao + h);
                        v[0] += x * y;
                        Vec tau = {};
                        for (int c = 1; c < 4; ++c) {
                            const Vec da = loadv(ao + h + c * B);
                            const Vec dt = loadv(tmp + t + c * B);
                            v[c] += x * da + y * dt;
                            tau += da * dt;
                        }
                        v[4] += tau;
                    }
                    for (int c = 0; c < 5; ++c) storev(out + c * B + g, v[c]);
                }
            }
        } else {
            used = (i0 + width) * B;
            // GGA shares the packed band across short reflected updates.
            // Use the same precision for both directions and all four tiles.
            if (!split) {
                gga_product(i0, width, k, ld, bins, ao_bins, ao32, packed, tmp);
            } else {
                gga_product(i0, width, k, ld, bins, ao_bins, ao, tile, tmp);
            }
        }
    }

    if (nc != gga_nvars) {
        // Restore the reflected half for rho and any gradients once per panel.
        // The meta-GGA kinetic density already includes a factor of 1/2.
        for (int u = 0; u < group; ++u) {
            double *out = rho_out + u * nc * B;
#pragma omp simd
            for (int g = 0; g < count * B; ++g) out[g] *= 2.0;
        }
    } else {
        // Keep four field reductions in registers across all AOs.
        for (int g = 0; g < B; g += lanes * dm_rows) {
            Vec sum[4][dm_rows] = {};
            for (int i = 0; i < used; i += B) {
                for (int j = 0; j < dm_rows; ++j) {
                    const int h = i + g + j * lanes;
                    const Vec t = loadv(tmp + h);
                    for (int c = 0; c < 4; ++c) sum[c][j] += t * loadv(ao + c * stride + h);
                }
            }
            for (int c = 0; c < 4; ++c) {
                for (int j = 0; j < dm_rows; ++j) {
                    const Vec t = sum[c][j];
                    storev(rho_out + c * B + g + j * lanes, (c == 0) ? t : t + t);
                }
            }
        }
    }
}

// Let u, q and t be the weighted derivatives with respect to rho, grad rho
// and tau. At each point the dot product of the packed fields gives V_ij directly.
//
// nc   Bra fields for i    Ket fields for j
// 1    phi_i               u*phi_j
// 4    (phi_i, h_i)        (h_j, phi_j)
// 5    (phi_i, grad_i)     (u*phi_j + q.grad_j, q*phi_j + t*grad_j/2)
//
// Here grad_i = grad(phi_i), h_i = u*phi_i/2 + q.grad_i.
// Only GGA needs a spin-dependent second bra field.

// Encode grid_bins + scale * ln(4.5 * s2) / 2 for squared CS norm s2.
// Treat s2 <= 1e-300 as negligible, keeping subnormals out of the binary64
// exponent extraction. For s2 = 2^exp * (1 + m), 0 <= m < 1, replace
// ln(1 + m) by m - (1 - ln 2)*m^2. The excess vanishes at both endpoints
// and peaks at m = 1/(2*(1 - ln 2)) - 1 with excess < 0.020. This favors
// keeping pairs. The bin rounds up and saturates at 0 and 255 before
// the caller caps it by the radial AO bin to fit the matrix pocket.
//
// The two half-logs give a pair margin of 4.5 on S_i*S_j. On 50,551
// taxol/def2-TZVP PBE panels, discarded tails accumulated to 1.03e-10
// without a margin. With 4.5 the observed error was below 2e-11.
static inline uint8_t cs_score_bin(double s2, int grid_bins, double scale) {
    if (!(s2 > 1e-300)) return 0;
    uint64_t u;
    std::memcpy(&u, &s2, sizeof(u));
    const int exp = int((u >> 52) & 0x7FF) - 1023;
    u = (u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double f;
    std::memcpy(&f, &u, sizeof(f));
    const double m = f - 1.0;
    const double ln_upper = 0.6931471805599453 * exp + m * (1.0 - 0.3068528194400547 * m);
    const double val = grid_bins + 0.5 * (ln_upper + 1.5040773967762742) * scale;
    if (val <= 0.0) return 0;
    return val > 254.0 ? uint8_t(255) : uint8_t(val + 1.0);
}

// Bound |dV_ij| by S_i S_j with S_i^2 = sum_g [(|u|+|q|) phi_i^2
// + (|t|/2+|q|) |grad phi_i|^2]. Use the shared AO copy for screening
// except when tiny incremental weights could underflow in FP32.
template<int spins, class T, class Save>
static void mgga_scores(int n, const T *ao, const double *wv, Save save) {
    constexpr int pitch = sizeof(T) == 4 ? float_stride : mgga_ao_stride;
    constexpr int step = sizeof(Vec) / sizeof(T);
    using V = decltype(loadv(ao));
    alignas(64) T c0[spins][B], cg[spins][B];
    for (int u = 0; u < spins; ++u) {
        const double *w = wv + u * 5 * B;
#pragma omp simd
        for (int g = 0; g < B; ++g) {
            const double q = std::sqrt(w[B+g]*w[B+g]
                                     + w[2*B+g]*w[2*B+g]
                                     + w[3*B+g]*w[3*B+g]);
            c0[u][g] = std::abs(w[g]) + q;
            cg[u][g] = 0.5 * std::abs(w[4*B+g]) + q;
        }
    }
    for (int r = 0; r < n; ++r) {
        const T *k = ao + size_t(r) * pitch;
        V acc[spins] = {};
        for (int g = 0; g < B; g += step) {
            const V val = loadv(k + g), gx = loadv(k + B + g);
            const V gy = loadv(k + 2*B + g), gz = loadv(k + 3*B + g);
            const V g2 = gx*gx + gy*gy + gz*gz;
            for (int u = 0; u < spins; ++u)
                acc[u] += loadv(c0[u] + g) * (val * val) + loadv(cg[u] + g) * g2;
        }
        if constexpr (spins == 2) save(r, hsum(acc[0]), hsum(acc[1]));
        else save(r, hsum(acc[0]));
    }
}

template<class T>
static void weight_ket(int nc, int stride, const T *wv, const T *ao_base,
                       T *weighted, int width, const int *perm = nullptr) {
    const int ao_step = (nc == mgga_nvars) ? (sizeof(T) == 4 ? float_stride : mgga_ao_stride) : B;
    for (int c = 0; c < width; ++c) {
        const int r = perm ? perm[c] : c;
        const T *ket = ao_base + size_t(r) * ao_step;
        if (nc == lda_nvars) {
            T *dst = weighted + c * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) dst[g] = wv[g] * ket[g];
        } else if (nc == mgga_nvars) {
            T *dst = weighted + c * 4 * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const T val = ket[g];
                const T gx = ket[B + g];
                const T gy = ket[2 * B + g];
                const T gz = ket[3 * B + g];
                const T wt = T(0.5) * wv[4 * B + g];
                dst[g]         = wv[g] * val + wv[B + g] * gx
                                        + wv[2 * B + g] * gy + wv[3 * B + g] * gz;
                dst[B + g]     = wt * gx + wv[B + g] * val;
                dst[2 * B + g] = wt * gy + wv[2 * B + g] * val;
                dst[3 * B + g] = wt * gz + wv[3 * B + g] * val;
            }
        } else {
            T *dst = weighted + c * 2 * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                dst[B + g] = ket[g];
                dst[g] = T(0.5) * wv[g] * ket[g]
                       + wv[B + g] * ket[stride + g]
                       + wv[2 * B + g] * ket[2 * stride + g]
                       + wv[3 * B + g] * ket[3 * stride + g];
            }
        }
    }
}

// Weight two UKS spin channels simultaneously for LDA or meta-GGA
// so AO values and gradients are loaded once into registers for both weighted kets.
template<class T>
static void weight_ket_uks(int nc, const T *wv0, const T *wv1, const T *ao_base,
                           T *w_dst0, T *w_dst1, int w0, int w1,
                           const int *perm = nullptr) {
    const int common = std::min(w0, w1);
    const int ao_step = (nc == mgga_nvars) ? (sizeof(T) == 4 ? float_stride : mgga_ao_stride) : B;
    const int depth = (nc == mgga_nvars) ? 4 * B : B;
    for (int c = 0; c < common; ++c) {
        const int r = perm ? perm[c] : c;
        const T *k = ao_base + size_t(r) * ao_step;
        if (nc == lda_nvars) {
            T *d0 = w_dst0 + c * B, *d1 = w_dst1 + c * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const T val = k[g];
                d0[g] = wv0[g] * val;
                d1[g] = wv1[g] * val;
            }
        } else {
            T *d0 = w_dst0 + c * 4 * B, *d1 = w_dst1 + c * 4 * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const T val = k[g];
                const T gx = k[B + g];
                const T gy = k[2 * B + g];
                const T gz = k[3 * B + g];
                const T wt0 = T(0.5) * wv0[4 * B + g];
                const T wt1 = T(0.5) * wv1[4 * B + g];
                d0[g]         = wv0[g] * val + wv0[B + g] * gx
                                       + wv0[2 * B + g] * gy + wv0[3 * B + g] * gz;
                d0[B + g]     = wt0 * gx + wv0[B + g] * val;
                d0[2 * B + g] = wt0 * gy + wv0[2 * B + g] * val;
                d0[3 * B + g] = wt0 * gz + wv0[3 * B + g] * val;
                d1[g]         = wv1[g] * val + wv1[B + g] * gx
                                       + wv1[2 * B + g] * gy + wv1[3 * B + g] * gz;
                d1[B + g]     = wt1 * gx + wv1[B + g] * val;
                d1[2 * B + g] = wt1 * gy + wv1[2 * B + g] * val;
                d1[3 * B + g] = wt1 * gz + wv1[3 * B + g] * val;
            }
        }
    }
    if (w0 > common)
        weight_ket(nc, 0, wv0, perm ? ao_base : ao_base + common * ao_step,
                   w_dst0 + common * depth, w0 - common, perm ? perm + common : nullptr);
    if (w1 > common)
        weight_ket(nc, 0, wv1, perm ? ao_base : ao_base + common * ao_step,
                   w_dst1 + common * depth, w1 - common, perm ? perm + common : nullptr);
}

// Lazily zero only the pocket rows [0, zeroed_rows) reached so far in this
// chunk and track the active column span [0, active_cols).
//
// Why lazy span tracking is needed: pocket_rows x pocket_cols is sized for the
// chunk's full vbins union (~2.2 MB/spin on taxol), whereas sparse incremental
// updates (mag << 1) or peripheral chunks touch only a small leading prefix of
// high-pbins shells. Zeroing and flushing the full pocket on every chunk caused
// ~48 GB of redundant zero traffic on full-grid taxol updates.
//
// Why pocket_end snaps to exact shell boundaries: Cauchy-Schwarz screening can
// drop individual AOs inside a shell. Snapping need_rows and need_cols to the
// end of the highest touched shell guarantees no shell straddles zeroed_rows
// (preventing reads of uninitialized rows during shell flush) or active_cols
// (preventing partially symmetrized shell blocks in [0, ac)^2).
static inline void prepare_pocket_span(int pocket_rows, int pocket_cols, int n_act, int bra_act,
                                       const int *pocket_idx, const int *pocket_end,
                                       double *&v, vector<double> &pocket_buf,
                                       int &zeroed_rows, int &active_cols) {
    if (bra_act == 0) return;
    int max_c = 0;
    for (int r = 0; r < bra_act; ++r)
        if (pocket_idx[r] > max_c) max_c = pocket_idx[r];
    int max_r = max_c;
    for (int r = bra_act; r < n_act; ++r)
        if (pocket_idx[r] > max_r) max_r = pocket_idx[r];
    const int need_cols = pocket_end[max_c];
    const int need_rows = pocket_end[max_r];
    if (!zeroed_rows) {
        const size_t psize = size_t(pocket_rows) * pocket_cols;
        if (pocket_buf.size() < psize + 8) pocket_buf.resize(psize + 8);
        v = align64(pocket_buf.data());
    }
    if (need_rows > zeroed_rows) {
        std::fill_n(v + size_t(zeroed_rows) * pocket_cols,
                    size_t(need_rows - zeroed_rows) * pocket_cols, 0.0);
        zeroed_rows = need_rows;
    }
    if (need_cols > active_cols) active_cols = need_cols;
}

// Fused dual-spin UKS matrix contraction for spin-independent bras (LDA and
// meta-GGA): transposes the shared bra once and packs cols/2 alpha kets +
// cols/2 beta kets per tile, halving bra L2 streaming and AO loads in weight_ket.
// GGA is excluded because its second bra field h_i is spin-dependent
// (fusing GGA UKS saved <0.2% overall for +16 KB binary size).
static void eval_panel_matrix_uks(int n, int nc, int pocket_rows, int pocket_cols,
                                  int grid_bins, int base_bins, double scale, float *packed, double limit,
                                  const float *ao32, int *splits,
                                  const int *ao_index, const int *ao_to_pocket,
                                  const int *pocket_end, int *pocket_idx,
                                  int *perm, uint8_t *raw_bins, uint8_t *cs_bins,
                                  const uint8_t *ao_bins, const double *ao, const double *wv,
                                  double *vp[2], vector<double> pocket_buf[2],
                                  int zeroed_rows[2], int active_cols[2],
                                  vector<double> &transpose_buf, vector<double> &work) {
    static_assert(cols % 2 == 0);
    constexpr int half_cols = cols / 2;
    constexpr int fields = 4 * B;
    const int depth = (nc == lda_nvars) ? B : fields;

    double mag[2];
    int bins_s[2] = {base_bins, base_bins}, bra_w[2] = {}, n_s[2] = {};
    for (int s = 0; s < 2; ++s) {
        const double *wvs = wv + s * nc * B;
        double m = 0.0;
#pragma omp simd reduction(+:m)
        for (int g = 0; g < B; ++g) {
            if (nc == lda_nvars) {
                m += std::abs(wvs[g]);
            } else {
                m += std::abs(wvs[g]) + 2.0 * (std::abs(wvs[B + g]) + std::abs(wvs[2 * B + g])
                                             + std::abs(wvs[3 * B + g])) + 1.5 * std::abs(wvs[4 * B + g]);
            }
        }
        mag[s] = m;
        if (m == 0.0) continue;
        if (m < 1.0) bins_s[s] += int(-scale * std::log(m));
        while (bra_w[s] < n && 2 * ao_bins[bra_w[s]] >= bins_s[s]) ++bra_w[s];
        if (bra_w[s] > 0) {
            n_s[s] = n;
            while (ao_bins[n_s[s] - 1] + ao_bins[0] < bins_s[s]) --n_s[s];
        }
    }
    if (bra_w[0] == 0 && bra_w[1] == 0) return;

    int n_max = std::max(n_s[0], n_s[1]);
    // Apply the cs_floor table to both spins together. The wider bra
    // sets the work and either small update can justify screening.
    constexpr int cs_min_bra = (lanes == 8) ? 72 : 48;
    const int init_max_bra = std::max(bra_w[0], bra_w[1]);
    const bool use_cs = scale > 0.0 && init_max_bra > cs_floor &&
                        (init_max_bra > cs_min_bra || std::min(mag[0], mag[1]) < 1e-2);
    const uint8_t *act_bins = ao_bins;
    const int *act_perm = nullptr;

    MatrixPrecision mp{use_cs ? packed : nullptr, limit, {}, splits};
    if (use_cs) {
        const double *wv0 = wv, *wv1 = wv + nc * B;
        // Clamp CS bins to the mag-adjusted radial label limit so the 4.5x CS
        // safety factor never resurrects orbitals already excluded by ao_bins
        // (preserving bw_cs <= bra_w, n_cs <= n_s, and V_pocket column bounds).
        const int mag_shift0 = (bins_s[0] - base_bins) / 2;
        const int mag_shift1 = (bins_s[1] - base_bins) / 2;
        const int tail_cap = (base_bins - 1) / 2;
        auto cap0 = [&](int r, uint8_t cs) -> uint8_t {
            const int lim = std::min(int(ao_bins[r]) - mag_shift0, r < bra_w[0] ? 255 : tail_cap);
            return lim <= 0 ? 0 : std::min<uint8_t>(uint8_t(lim), cs);
        };
        auto cap1 = [&](int r, uint8_t cs) -> uint8_t {
            const int lim = std::min(int(ao_bins[r]) - mag_shift1, r < bra_w[1] ? 255 : tail_cap);
            return lim <= 0 ? 0 : std::min<uint8_t>(uint8_t(lim), cs);
        };
        int bin_cnt[256] = {};
        int max_cbin = 0;
        if (nc == lda_nvars) {
            alignas(64) double aw0[B], aw1[B];
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                aw0[g] = std::abs(wv0[g]);
                aw1[g] = std::abs(wv1[g]);
            }
            for (int r = 0; r < n_max; ++r) {
                const double *p = ao + size_t(r) * B;
                Vec a0 = {}, a1 = {};
                for (int g = 0; g < B; g += lanes) {
                    const Vec v2 = loadv(p + g) * loadv(p + g);
                    a0 += loadv(aw0 + g) * v2;
                    a1 += loadv(aw1 + g) * v2;
                }
                const uint8_t b0 = (r < n_s[0]) ? cap0(r, cs_score_bin(hsum(a0), grid_bins, scale)) : 0;
                const uint8_t b1 = (r < n_s[1]) ? cap1(r, cs_score_bin(hsum(a1), grid_bins, scale)) : 0;
                const uint8_t b = std::max(b0, b1);
                mp.bound[b] = std::max(mp.bound[b], std::max(hsum(a0), hsum(a1)));
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        } else {
            auto save = [&](int r, double a0, double a1) {
                const uint8_t b0 = r < n_s[0] ? cap0(r, cs_score_bin(a0, grid_bins, scale)) : 0;
                const uint8_t b1 = r < n_s[1] ? cap1(r, cs_score_bin(a1, grid_bins, scale)) : 0;
                const uint8_t b = std::max(b0, b1);
                mp.bound[b] = std::max(mp.bound[b], std::max(a0, a1));
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            };
            if (std::min(mag[0], mag[1]) >= 1e-8) mgga_scores<2>(n_max, ao32, wv, save);
            else mgga_scores<2>(n_max, ao, wv, save);
        }
        if (2 * max_cbin < base_bins) return;
        mp.prepare(max_cbin);
        const int min_cbin = std::max(1, base_bins - max_cbin);
        int n_cs = 0, bw_cs = 0;
        for (int b = max_cbin; b >= min_cbin; --b) {
            const int c = bin_cnt[b];
            bin_cnt[b] = n_cs;
            n_cs += c;
            if (2 * b >= base_bins) bw_cs = n_cs;
        }
        for (int r = 0; r < n_max; ++r) {
            const int b = raw_bins[r];
            if (b < min_cbin) continue;
            const int pos = bin_cnt[b]++;
            perm[pos] = r;
            cs_bins[pos] = uint8_t(b);
            pocket_idx[pos] = ao_to_pocket[ao_index[r]];
        }
        act_bins = cs_bins;
        act_perm = perm;
        n_max = n_s[0] = n_s[1] = n_cs;
        bra_w[0] = bra_w[1] = bw_cs;
        bins_s[0] = bins_s[1] = base_bins;
    } else {
        for (int r = 0; r < n_max; ++r) pocket_idx[r] = ao_to_pocket[ao_index[r]];
    }

    for (int s = 0; s < 2; ++s) {
        prepare_pocket_span(pocket_rows, pocket_cols, n_s[s], bra_w[s],
                            pocket_idx, pocket_end, vp[s], pocket_buf[s],
                            zeroed_rows[s], active_cols[s]);
    }

    const int max_bra = std::max(bra_w[0], bra_w[1]);
    const int ldb = (max_bra + mr - 1) / mr * mr;
    const size_t len = size_t(ldb) * depth + 8;
    if (transpose_buf.size() < len) transpose_buf.resize(len);
    double *bra = align64(transpose_buf.data());
    mp.plan(act_bins, base_bins, n_max, max_bra, half_cols);
    pack_bra(mp, nc, depth, act_perm, ao, ao32, bra);
    alignas(64) float weights32[10 * B], ket32[cols * fields];
    if (mp.weak) std::copy_n(wv, 2 * nc * B, weights32);

    const int ldv = ldb;
    const size_t tile_size = size_t(cols) * ldv;
    const size_t work_size = tile_size + size_t(cols) * depth + 16;
    if (work.size() < work_size) work.resize(work_size);
    double *block = align64(work.data());
    double *weighted = align64(block + tile_size);

    int end_s[2] = {bra_w[0], bra_w[1]};
    const int ao_step = (nc == mgga_nvars) ? mgga_ao_stride : B;
    for (int i0 = 0; i0 < n_max; ) {
        int w_s[2], k_s[2];
        for (int s = 0; s < 2; ++s) {
            w_s[s] = std::max(0, std::min(half_cols, n_s[s] - i0));
            k_s[s] = !w_s[s] ? 0 : ((i0 < bra_w[s]) ? std::min(bra_w[s], i0 + w_s[s])
                                                     : shrink_limit(act_bins, bins_s[s], i0, end_s[s]));
        }
        if (!k_s[0] && !k_s[1]) break;

        if (k_s[0] && k_s[1]) {
            const int k_max = std::max(k_s[0], k_s[1]);
            const int split = mp.split(i0, k_max);
            auto pack = [&](const auto *a, const auto *w, auto *dst) {
                weight_ket_uks(nc, w, w + nc * B, act_perm ? a : a + i0 * ao_step,
                               dst, dst + half_cols * depth, w_s[0], w_s[1],
                               act_perm ? act_perm + i0 : nullptr);
                for (int u = 0; u < 2; ++u)
                    std::fill(dst + (u * half_cols + w_s[u]) * depth,
                              dst + (u + 1) * half_cols * depth, 0);
            };
            if (split) pack(ao, wv, weighted);
            else pack(ao32, weights32, ket32);
            if (nc == lda_nvars) {
                matrix_product<B>(bra, weighted, block, ldv, k_max, split, packed, ket32);
            } else {
                matrix_product<fields>(bra, weighted, block, ldv, k_max, split, packed, ket32);
            }

            int stop0[half_cols], stop1[half_cols];
            double *dest0[half_cols], *dest1[half_cols];
            for (int i = 0; i < w_s[0]; ++i) {
                const int row = i0 + i;
                if (row >= bra_w[0]) end_s[0] = shrink_limit(act_bins, bins_s[0], row, end_s[0]);
                stop0[i] = std::min(end_s[0], row + 1);
                dest0[i] = vp[0] + size_t(pocket_idx[row]) * pocket_cols;
            }
            for (int i = 0; i < w_s[1]; ++i) {
                const int row = i0 + i;
                if (row >= bra_w[1]) end_s[1] = shrink_limit(act_bins, bins_s[1], row, end_s[1]);
                stop1[i] = std::min(end_s[1], row + 1);
                dest1[i] = vp[1] + size_t(pocket_idx[row]) * pocket_cols;
            }

            if (w_s[0] == half_cols && w_s[1] == half_cols) {
                const int c0 = *std::min_element(stop0, stop0 + half_cols);
                const int c1 = *std::min_element(stop1, stop1 + half_cols);
                const int common = std::min(c0, c1);
                for (int j = 0; j < common; ++j) {
                    const int col = pocket_idx[j];
#pragma GCC unroll 4
                    for (int r = 0; r < half_cols; ++r)
                        dest0[r][col] += block[r * ldv + j];
#pragma GCC unroll 4
                    for (int r = 0; r < half_cols; ++r)
                        dest1[r][col] += block[(half_cols + r) * ldv + j];
                }
                for (int r = 0; r < half_cols; ++r)
                    for (int j = common; j < stop0[r]; ++j)
                        dest0[r][pocket_idx[j]] += block[r * ldv + j];
                for (int r = 0; r < half_cols; ++r)
                    for (int j = common; j < stop1[r]; ++j)
                        dest1[r][pocket_idx[j]] += block[(half_cols + r) * ldv + j];
            } else {
                for (int r = 0; r < w_s[0]; ++r)
                    for (int j = 0; j < stop0[r]; ++j)
                        dest0[r][pocket_idx[j]] += block[r * ldv + j];
                for (int r = 0; r < w_s[1]; ++r)
                    for (int j = 0; j < stop1[r]; ++j)
                        dest1[r][pocket_idx[j]] += block[(half_cols + r) * ldv + j];
            }
            i0 += half_cols;
        } else {
            // Use the full tile width when only one spin is active, even from the first tile.
            const int s = k_s[0] ? 0 : 1;
            const int width = std::min(cols, n_s[s] - i0);
            const int k = (i0 < bra_w[s]) ? std::min(bra_w[s], i0 + width)
                                          : shrink_limit(act_bins, bins_s[s], i0, end_s[s]);
            const int split = mp.split(i0, k);
            weight_ket(nc, 0, wv + s * nc * B, act_perm ? ao : ao + i0 * ao_step,
                       weighted, width, act_perm ? act_perm + i0 : nullptr);
            std::fill(weighted + width * depth, weighted + cols * depth, 0.0);
            if (nc == lda_nvars) {
                matrix_product<B>(bra, weighted, block, ldv, k, split, packed, ket32);
            } else {
                matrix_product<fields>(bra, weighted, block, ldv, k, split, packed, ket32);
            }
            for (int i = 0; i < width; ++i) {
                const int row = i0 + i;
                if (row >= bra_w[s]) end_s[s] = shrink_limit(act_bins, bins_s[s], row, end_s[s]);
                const int st = std::min(end_s[s], row + 1);
                double *dst = vp[s] + size_t(pocket_idx[row]) * pocket_cols;
                for (int j = 0; j < st; ++j)
                    dst[pocket_idx[j]] += block[i * ldv + j];
            }
            i0 += width;
        }
    }
}

// Contract the weighted XC derivatives with the AO panel for one spin channel
// using pointwise bilinear Cauchy-Schwarz screening, and scatter the local lower
// triangle into the chunk's rectangular pocket matrix v (pocket_rows x pocket_cols).
static void eval_panel_matrix(int n, int nc, int pocket_rows, int pocket_cols,
                              int grid_bins, int base_bins, double scale, float *packed, double limit,
                              const float *ao32, int *splits,
                              const int *ao_index, const int *ao_to_pocket,
                              const int *pocket_end, int *pocket_idx,
                              int *perm, uint8_t *raw_bins, uint8_t *cs_bins,
                              const uint8_t *ao_bins,
                              const double *ao, const double *wv, double *&v,
                              vector<double> &pocket_buf, int &zeroed_rows, int &active_cols,
                              int &prefix, int &ldb, double *&bra,
                              vector<double> &transpose_buf, vector<double> &work) {
    constexpr int fields = 4 * B;
    const int stride = n * B;

    double mag = 0.0;
#pragma omp simd reduction(+:mag)
    for (int g = 0; g < B; ++g) {
        if (nc == lda_nvars) {
            mag += std::abs(wv[g]);
        } else {
            mag += std::abs(wv[g]) + 2.0 * (std::abs(wv[B + g]) + std::abs(wv[2 * B + g])
                                          + std::abs(wv[3 * B + g]));
        }
    }
    if (nc == mgga_nvars) {
#pragma omp simd reduction(+:mag)
        for (int g = 0; g < B; ++g) mag += 1.5 * std::abs(wv[4 * B + g]);
    }
    if (mag == 0.0) return;

    int bins = base_bins;
    if (mag < 1.0) bins += int(-scale * std::log(mag));
    int bra_width = 0;
    while (bra_width < n && 2 * ao_bins[bra_width] >= bins) ++bra_width;
    if (!bra_width) return;
    while (ao_bins[n - 1] + ao_bins[0] < bins) --n;

    const int depth = (nc == lda_nvars) ? B : (nc == mgga_nvars ? fields : 2 * B);
    // GGA uses a higher bra threshold (120/80 vs 72/48) because its CS norm pass
    // also computes and writes h_all (n * B doubles) before contracting.
    const int cs_min_bra = (nc == gga_nvars) ? ((lanes == 8) ? 120 : 80) : ((lanes == 8) ? 72 : 48);
    const bool use_cs = scale > 0.0 && bra_width > cs_floor && (bra_width > cs_min_bra || mag < 1e-2);
    const uint8_t *act_bins = ao_bins;
    const int *act_perm = nullptr;
    double *h_all = nullptr;
    size_t h_size = 0;

    MatrixPrecision mp{use_cs ? packed : nullptr, limit, {}, splits};
    if (use_cs) {
        // Monotonicity cap against mag-adjusted ao_bins (see eval_panel_matrix_uks).
        const int mag_shift = (bins - base_bins) / 2;
        const int tail_cap = (base_bins - 1) / 2;
        auto cap_bin = [&](int r, uint8_t cs) -> uint8_t {
            const int lim = std::min(int(ao_bins[r]) - mag_shift, r < bra_width ? 255 : tail_cap);
            return lim <= 0 ? 0 : std::min<uint8_t>(uint8_t(lim), cs);
        };
        int bin_cnt[256] = {};
        int max_cbin = 0;
        if (nc == gga_nvars) {
            // Pointwise GGA Cauchy-Schwarz bound:
            //   |phi_i * h_j + h_i * phi_j| <= sqrt(w2 * phi_i^2 + h_i^2 / w2) * (..._j)
            // for any w2(g) > 0; choosing w2 = |0.5 * wv0| + |q| balances the two terms
            // when h ~ w2 * phi. Precomputing h_all here avoids recomputing h_r during
            // both bra transposition and ket packing.
            h_size = size_t(n) * B;
            const int max_ldv = (n + mr - 1) / mr * mr;
            const size_t max_work = h_size + size_t(cols) * max_ldv + size_t(cols) * depth + 32;
            if (work.size() < max_work) work.resize(max_work);
            h_all = align64(work.data());

            alignas(64) double half_wv0[B], w2[B], inv_w2[B];
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const double hw0 = 0.5 * wv[g];
                half_wv0[g] = hw0;
                const double q = std::sqrt(wv[B + g] * wv[B + g]
                                         + wv[2 * B + g] * wv[2 * B + g]
                                         + wv[3 * B + g] * wv[3 * B + g]);
                const double w = std::abs(hw0) + q;
                w2[g] = w;
                inv_w2[g] = (w > 0.0) ? (1.0 / w) : 0.0;
            }
            for (int r = 0; r < n; ++r) {
                const double *p = ao + size_t(r) * B;
                const double *gx = p + stride, *gy = p + 2 * stride, *gz = p + 3 * stride;
                double *hr = h_all + size_t(r) * B;
                Vec acc = {};
                for (int g = 0; g < B; g += lanes) {
                    const Vec val = loadv(p + g);
                    const Vec h = loadv(half_wv0 + g) * val
                                + loadv(wv + B + g) * loadv(gx + g)
                                + loadv(wv + 2 * B + g) * loadv(gy + g)
                                + loadv(wv + 3 * B + g) * loadv(gz + g);
                    storev(hr + g, h);
                    acc += loadv(w2 + g) * (val * val) + loadv(inv_w2 + g) * (h * h);
                }
                const uint8_t b = cap_bin(r, cs_score_bin(hsum(acc), grid_bins, scale));
                mp.bound[b] = std::max(mp.bound[b], hsum(acc));
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        } else if (nc == lda_nvars) {
            alignas(64) double aw[B];
#pragma omp simd
            for (int g = 0; g < B; ++g) aw[g] = std::abs(wv[g]);
            for (int r = 0; r < n; ++r) {
                const double *p = ao + size_t(r) * B;
                Vec acc = {};
                for (int g = 0; g < B; g += lanes) {
                    const Vec val = loadv(p + g);
                    acc += loadv(aw + g) * (val * val);
                }
                const uint8_t b = cap_bin(r, cs_score_bin(hsum(acc), grid_bins, scale));
                mp.bound[b] = std::max(mp.bound[b], hsum(acc));
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        } else {
            auto save = [&](int r, double score) {
                const uint8_t b = cap_bin(r, cs_score_bin(score, grid_bins, scale));
                mp.bound[b] = std::max(mp.bound[b], score);
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            };
            if (mag >= 1e-8) mgga_scores<1>(n, ao32, wv, save);
            else mgga_scores<1>(n, ao, wv, save);
        }
        if (2 * max_cbin < base_bins) return;
        mp.prepare(max_cbin);
        const int min_cbin = std::max(1, base_bins - max_cbin);
        int n_cs = 0, bw_cs = 0;
        for (int b = max_cbin; b >= min_cbin; --b) {
            const int c = bin_cnt[b];
            bin_cnt[b] = n_cs;
            n_cs += c;
            if (2 * b >= base_bins) bw_cs = n_cs;
        }
        for (int r = 0; r < n; ++r) {
            const int b = raw_bins[r];
            if (b < min_cbin) continue;
            const int pos = bin_cnt[b]++;
            perm[pos] = r;
            cs_bins[pos] = uint8_t(b);
            pocket_idx[pos] = ao_to_pocket[ao_index[r]];
        }
        act_bins = cs_bins;
        act_perm = perm;
        n = n_cs;
        bra_width = bw_cs;
        bins = base_bins;
    } else {
        for (int r = 0; r < n; ++r) pocket_idx[r] = ao_to_pocket[ao_index[r]];
    }

    prepare_pocket_span(pocket_rows, pocket_cols, n, bra_width,
                        pocket_idx, pocket_end, v, pocket_buf,
                        zeroed_rows, active_cols);

    mp.plan(act_bins, bins, n, bra_width, cols);
    if (act_perm || bra_width > prefix) {
        prefix = act_perm ? 0 : bra_width;
        ldb = (bra_width + mr - 1) / mr * mr;
        const size_t len = size_t(ldb) * depth + 8;
        if (transpose_buf.size() < len) transpose_buf.resize(len);
        bra = align64(transpose_buf.data());
        pack_bra(mp, nc, depth, act_perm, ao, ao32, bra, h_all);
    }
    alignas(64) float weights32[5 * B], ket32[cols * fields];
    if (mp.weak && !h_all) std::copy_n(wv, nc * B, weights32);

    const int cached_kets = (nc == gga_nvars && !act_perm) ? std::min(n, padded_cols(bra_width)) : 0;
    const int ldv = ldb;
    const size_t tile_size = size_t(cols) * ldv;
    double *block, *tmp;
    if (h_all) {
        block = align64(h_all + h_size);
        tmp = align64(block + tile_size);
    } else {
        const size_t work_size = tile_size + size_t(std::max(cols, padded_cols(cached_kets))) * depth + 16;
        if (work.size() < work_size) work.resize(work_size);
        block = align64(work.data());
        tmp = align64(block + tile_size);
    }

    if (cached_kets) {
        weight_ket(nc, stride, wv, ao, tmp, cached_kets);
        for (int j = 0; j < bra_width; j += mr)
            transpose_ao(std::min(mr, bra_width - j), B, tmp + 2 * j * B,
                         bra + (2 * j + mr) * B, mr, 2 * B);
    }

    int end = bra_width;
    const int ao_step = (nc == mgga_nvars) ? mgga_ao_stride : B;
    for (int i0 = 0; i0 < n; i0 += cols) {
        const int width = std::min(cols, n - i0);
        const int k = (i0 < bra_width) ? std::min(bra_width, i0 + width)
                                       : shrink_limit(act_bins, bins, i0, end);
        if (!k) break;

        const int split = mp.split(i0, k);
        double *weighted = tmp;
        auto pack = [&](const auto *a, const auto *w, auto *dst) {
            if (h_all) {
                for (int i = 0; i < width; ++i) {
                    const int r = act_perm[i0 + i];
                    std::copy_n(h_all + size_t(r) * B, B, dst + 2 * i * B);
                    std::copy_n(a + size_t(r) * B, B, dst + (2 * i + 1) * B);
                }
            } else {
                weight_ket(nc, stride, w, act_perm ? a : a + i0 * ao_step,
                           dst, width, act_perm ? act_perm + i0 : nullptr);
            }
            std::fill(dst + width * depth, dst + cols * depth, 0);
        };
        if (i0 < cached_kets) {
            weighted += i0 * 2 * B;
            std::fill(weighted + width * depth, weighted + cols * depth, 0.0);
        } else if (split) pack(ao, wv, weighted);
        else pack(ao32, weights32, ket32);
        if (nc == lda_nvars) {
            matrix_product<B>(bra, weighted, block, ldv, k, split, packed, ket32);
        } else if (nc == mgga_nvars) {
            matrix_product<fields>(bra, weighted, block, ldv, k, split, packed, ket32);
        } else {
            matrix_product<2 * B>(bra, weighted, block, ldv, k, split, packed, ket32);
        }

        // Share column indices across grouped pocket rows, then finish each tail.
        int stop[cols];
        double *dest[cols];
        for (int i = 0; i < width; ++i) {
            const int row = i0 + i;
            if (row >= bra_width) end = shrink_limit(act_bins, bins, row, end);
            stop[i] = std::min(end, row + 1);
            dest[i] = v + size_t(pocket_idx[row]) * pocket_cols;
        }
        int i = 0;
        for (; i + scatter_rows <= width; i += scatter_rows) {
            const int common = *std::min_element(stop + i, stop + i + scatter_rows);
            for (int j = 0; j < common; ++j) {
                const int col = pocket_idx[j];
#pragma GCC unroll 6
                for (int r = i; r < i + scatter_rows; ++r)
                    dest[r][col] += block[r * ldv + j];
            }
            for (int r = i; r < i + scatter_rows; ++r)
                for (int j = common; j < stop[r]; ++j)
                    dest[r][pocket_idx[j]] += block[r * ldv + j];
        }
        for (; i < width; ++i) {
            for (int j = 0; j < stop[i]; ++j)
                dest[i][pocket_idx[j]] += block[i * ldv + j];
        }
    }
}

// One worker reuses these allocations across chunks. Both spins share the
// AO layout but can touch different extents of the accumulation buffer.
struct MatrixBuffer {
    int rows = 0, cols = 0, n_pshell = 0;
    vector<int> ao_to_pocket, pocket_end, pshell_id, pshell_off, act_pshell;
    vector<uint8_t> pbins;
    vector<double> storage[2];
    double *vp[2];
    int zeroed_rows[2], active_cols[2];

    MatrixBuffer(int nao, int nbas)
        : ao_to_pocket(nao), pocket_end(nao), pshell_id(nbas), pshell_off(nbas),
          act_pshell(nbas), pbins(nbas) {}
};

// Map global AO indices into the rectangular accumulation buffer for this chunk.
//
// Across panels in [p0, p1), every panel AO satisfies cs_bin <= ao_bins <= pbins[sh].
// In eval_panel_matrix, row r requires ao_bins[r] + max_bin >= vbins and column
// j < bra_width requires 2 * ao_bins[j] >= vbins. Sorting chunk shells by descending
// pbins therefore guarantees:
//   - every scattered row lands in [0, buf.rows)  (pbins[sh] + max_pbin >= vbins)
//   - every scattered col lands in [0, buf.cols)  (2 * pbins[sh] >= vbins)
//
// pshell_id is populated in ascending global shell order (sh = 0..nbas-1) while
// pshell_off holds the descending-pbins pocket offset. Because pshell_id is strictly
// increasing, the flush loop (idx_w < idx_u => sh_j < sh_i) writes exclusively into
// the lower triangle of vs under shell_locks[sh_i].
static void prepare_matrix_buffer_layout(MatrixBuffer &buf, int p0, int p1, int nbas,
                                         const int *ao_loc, const uint8_t *mask,
                                         const int *lowest, int vbins) {
    buf.rows = buf.cols = buf.n_pshell = 0;
    for (int spin = 0; spin < 2; ++spin) {
        buf.vp[spin] = nullptr;
        buf.zeroed_rows[spin] = buf.active_cols[spin] = 0;
    }
    std::fill_n(buf.pbins.data(), nbas, uint8_t(0));
    int max_pbin = 0;
    for (int p = p0; p < p1; ++p) {
        const uint8_t *sb = mask + size_t(p) * nbas;
        const int low = lowest[p];
        for (int sh = 0; sh < nbas; ++sh) {
            const uint8_t b = sb[sh];
            if (b >= low && b > buf.pbins[sh]) {
                buf.pbins[sh] = b;
                if (b > max_pbin) max_pbin = b;
            }
        }
    }
    const int min_vbin = std::max(1, vbins - max_pbin);
    int bin_cnt[256] = {};
    for (int sh = 0; sh < nbas; ++sh) {
        const int b = buf.pbins[sh];
        if (b >= min_vbin) bin_cnt[b] += ao_loc[sh + 1] - ao_loc[sh];
    }
    for (int b = 255; b >= min_vbin; --b) {
        const int c = bin_cnt[b];
        bin_cnt[b] = buf.rows;
        buf.rows += c;
        if (2 * b >= vbins) buf.cols = buf.rows;
    }
    if (buf.cols > 0) {
        for (int sh = 0; sh < nbas; ++sh) {
            const int b = buf.pbins[sh];
            if (b < min_vbin) continue;
            const int poff = bin_cnt[b];
            const int len = ao_loc[sh + 1] - ao_loc[sh];
            bin_cnt[b] += len;
            buf.pshell_id[buf.n_pshell] = sh;
            buf.pshell_off[buf.n_pshell] = poff;
            ++buf.n_pshell;
            const int g0 = ao_loc[sh];
            for (int a = 0; a < len; ++a) {
                buf.ao_to_pocket[g0 + a] = poff + a;
                buf.pocket_end[poff + a] = poff + len;
            }
        }
    }
}

static void flush_matrix_buffer(MatrixBuffer &buf, int ns, int nbas, const int *ao_loc,
                                const uint8_t *vpairs, vector<omp_lock_t> &shell_locks, double *vs) {
    const int nao = ao_loc[nbas];
    const size_t matrix_size = size_t(nao) * nao;
    // Symmetrize the active [0, ac)^2 core square in L1/L2 cache, then flush
    // vpairs-admissible lower-triangle shell blocks for shells in [0, zr).
    //
    // Because pocket rows cover [0, zr) and pocket columns cover [0, ac) with ac <= zr:
    //
    //   u_in_cols (pi0 < ac)   w_in_cols (pj0 < ac)   Storage in vps
    //   false                  false                  tail x tail: never written, skip
    //   true                   true                   both halves summed in [0, ac)^2; contiguous
    //   false                  true                   only forward block (pi0, pj0) written; contiguous
    //   true                   false                  only transposed block (pj0, pi0) written; gather
    for (int spin = 0; spin < ns; ++spin) {
        const int zr = buf.zeroed_rows[spin];
        const int ac = buf.active_cols[spin];
        if (!ac) continue;
        double *vps = buf.vp[spin];
        for (int p = 0; p < ac; ++p) {
            double *rp = vps + size_t(p) * buf.cols;
            for (int q = 0; q < p; ++q) {
                const double s = rp[q] + vps[size_t(q) * buf.cols + p];
                rp[q] = s;
                vps[size_t(q) * buf.cols + p] = s;
            }
        }
        int n_act = 0;
        for (int u = 0; u < buf.n_pshell; ++u)
            if (buf.pshell_off[u] < zr) buf.act_pshell[n_act++] = u;
        double *vs_spin = vs + spin * matrix_size;
        for (int idx_u = 0; idx_u < n_act; ++idx_u) {
            const int u = buf.act_pshell[idx_u];
            const int sh_i = buf.pshell_id[u];
            const int gi0 = ao_loc[sh_i];
            const int ni = ao_loc[sh_i + 1] - gi0;
            const int pi0 = buf.pshell_off[u];
            const bool u_in_cols = (pi0 < ac);
            const uint8_t *vp_row = vpairs + size_t(sh_i) * nbas;
            if (!shell_locks.empty()) omp_set_lock(&shell_locks[sh_i]);
            for (int idx_w = 0; idx_w < idx_u; ++idx_w) {
                const int w = buf.act_pshell[idx_w];
                const int pj0 = buf.pshell_off[w];
                const bool w_in_cols = (pj0 < ac);
                if (!u_in_cols && !w_in_cols) continue;
                const int sh_j = buf.pshell_id[w];
                if (!vp_row[sh_j]) continue;
                const int gj0 = ao_loc[sh_j];
                const int nj = ao_loc[sh_j + 1] - gj0;
                if (w_in_cols) {
                    // Both u_in_cols && w_in_cols (already summed in core square)
                    // and !u_in_cols && w_in_cols (only forward row exists) are contiguous!
                    for (int a = 0; a < ni; ++a) {
                        double *dst = vs_spin + size_t(gi0 + a) * nao + gj0;
                        const double *src = vps + size_t(pi0 + a) * buf.cols + pj0;
#pragma omp simd
                        for (int b = 0; b < nj; ++b) dst[b] += src[b];
                    }
                } else {
                    // u_in_cols && !w_in_cols: only transposed block (pj0+b, pi0+a) exists.
                    for (int b = 0; b < nj; ++b) {
                        const double *src = vps + size_t(pj0 + b) * buf.cols + pi0;
                        for (int a = 0; a < ni; ++a)
                            vs_spin[size_t(gi0 + a) * nao + (gj0 + b)] += src[a];
                    }
                }
            }
            if (u_in_cols && vp_row[sh_i]) {
                for (int a = 0; a < ni; ++a) {
                    double *dst = vs_spin + size_t(gi0 + a) * nao + gi0;
                    const double *src = vps + size_t(pi0 + a) * buf.cols + pi0;
                    for (int b = 0; b <= a; ++b) dst[b] += src[b];
                }
            }
            if (!shell_locks.empty()) omp_unset_lock(&shell_locks[sh_i]);
        }
    }
}

// Grid operations over nb panels of B points. The two matrix pointers
// select the operation and the direction of the fields buffer.
//   dm      vs      fields[nb][ns][nc][B]
//   set     set     output weighted derivatives from the fused XC build
//   set     null    output density, or custom layout supplied by store_panel
//   null    set     input weighted derivatives for matrix construction
//
// Arrays use C order. ns is 1 for RKS or 2 for UKS. nc counts density
// fields (1 for LDA, 4 for GGA, 5 for meta-GGA).
//
// Grid and screening inputs
//   coords[nb][3][B]    Cartesian coordinates in bohr, padded to full panels
//   weights[size]       Quadrature weights for the unpadded points
//   mask[nb][nbas]      Shell bins from screen_panels
//   overlap, vpairs     Shell-pair overlap estimates and static XC mask
//   bins                Logarithmic screening bins per grid cutoff interval
//   grid_cutoff, cutoff Grid and density screening thresholds
//   imbalanced          Indicates whether the density matrix is strongly uneven
//                       across atoms. Enables conservative screening and FP64
//                       contractions to protect weak-density fragments.
//                       Set by the density pass and reused by the matrix pass.
//
// Basis and functional inputs
//   atm, bas, env       libcint atom, shell and numerical data
//   ao_loc[nbas+1]      Shell offsets into the nao global AOs
//   cart                Nonzero for Cartesian AOs, zero for real spherical AOs
//   dm[ns][nao][nao]    Real symmetric matrices before shell-pair masking
//   offsets[nb+1]       Panel boundaries in AONorm records
//   stats[][2]          Grid-owned FP32 records populated by panel_norms
//   local_xc            Native functional or LibXC
//   xc, nvar, fac       nfn LibXC handles, field counts and mixing factors
//   lda, gga, mgga      LibXC callbacks selected by nvar (1, 4 or 5)
//
// Outputs and incremental history
//   totals[3]           Accumulate electron counts in slots 0..ns-1 and
//                       total semilocal XC energy in slot 2
//   vs[ns][nao][nao]    Uninitialized output buffer for the full symmetric XC matrices
//   cache_v[ns][nao^2]  Stores vpairs-eligible lower-triangle XC entries across incremental calls
//   prev_wv             Previous weighted derivatives, may alias fields in a fused build
void integrate(
        int ns, int nc, int cart, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm, double *vs,
        int size, const double *coords, const double *weights, const uint8_t *mask,
        const double *overlap, const uint8_t *vpairs, int bins, double grid_cutoff,
        double cutoff, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, const int64_t *offsets, float *stats,
        double *totals, double *cache_v, const double *prev_wv, double *fields,
        StorePanel *store_panel, bool &imbalanced) {
    const bool build_density = dm != nullptr;
    const bool build_matrix = vs != nullptr;
    const int nb = (size + B - 1) / B;
    // tol is an absolute RMS roundoff target, independent of the screening
    // cutoffs. Density and matrix products use separate estimates. For one
    // XC matrix element, assume independent rounding over nb panels and
    // depth terms per dot product. With FP32 unit roundoff u = 2^-24 and
    // squared weighted norms from MatrixPrecision, test
    //     u^2 * nb * depth * score_i * score_j <= tol^2.
    // Correlated errors or amplification by XC derivatives can exceed tol.
    constexpr double tol = 1e-10;
    constexpr double fp_scale = tol / 0x1p-24;
    const int depth = (nc == lda_nvars ? 1 : nc == gga_nvars ? 2 : 4) * B;
    const double matrix_limit = fp_scale * fp_scale / (double(nb) * depth);
    const int nao = ao_loc[nbas];
    const size_t matrix_size = size_t(nao) * nao;
    // A product of two AO amplitudes adds their logarithmic labels.
    // Large coefficients can rescue a pair below the nominal density cutoff.
    const double bin_scale = -bins / std::log(std::min(grid_cutoff, .1));
    auto pair_bins = [&](double tol) {
        return 2 * bins - int(bins * std::log(tol) / std::log(grid_cutoff));
    };
    const int vbins = pair_bins(grid_cutoff * 100);
    int dbins = vbins;
    std::unique_ptr<double[]> dms;
    vector<double> row_norm2;
    // Two uint8_t AO labels sum to 0..510.
    double threshold[511] = {};
    if (build_density) {
        dms.reset(new double[ns * matrix_size]);
        double max_dm;
        const double dcut = screen_density(ns, nbas, bas, ao_loc, dm, overlap, cutoff,
                                           dms.get(), max_dm, imbalanced);
        dbins = pair_bins(dcut) - int(std::ceil(bin_scale * std::log(max_dm)));

        // The screened density changes on every call. Share the larger row
        // norm across spin channels so both halves of a UKS tile use one split.
        if (!imbalanced) {
            row_norm2.resize(nao);
            for (int i = 0; i < nao * ns; ++i) {
                const double *row = dms.get() + size_t(i)*nao;
                double sum = 0.;
#pragma omp simd reduction(+:sum)
                for (int j = 0; j < nao; ++j) sum += row[j]*row[j];
                row_norm2[i % nao] = std::max(row_norm2[i % nao], sum);
            }

            // Leave 10 bins of margin when trimming small D coefficients.
            // Earlier trimming distorts density derivatives in diffuse tails.
            constexpr int trim_margin = 10;
            for (int t = std::max(dbins, 0); t <= 510; ++t)
                threshold[t] = std::exp((dbins - trim_margin - 1 - t) / bin_scale);
        }
    }
    const double scale = imbalanced ? 0. : bin_scale;
    vector<int> widths(nb), lowest(nb);
    // The optional density callback also needs the matrix-eligible AO prefix.
    const int active_bins = (build_matrix || store_panel) ? std::min(dbins, vbins) : dbins;
    panel_widths(nb, nbas, active_bins, ao_loc, mask, lowest.data(), widths.data());
    const int max_width = *std::max_element(widths.begin(), widths.end());
    const size_t ao32_size = size_t(max_width) * (nc == mgga_nvars ? float_stride : B);
    const size_t band_size = build_density
        ? size_t(padded_d(max_width)) * (nc == gga_nvars ? density_band : density_cols) : 0;

    // Consecutive Hilbert panels share many shells. Accumulate their XC updates
    // in one rectangular matrix per worker and spin, then flush it to vs.
    // Grouping up to 48 panels amortizes setup and shell locking. Larger chunks
    // widen the active AO set and can leave workers idle on small grids.
    // Aim for at least four chunks per worker when enough panels are available.
    const int threads = omp_get_max_threads();
    const int chunk_panels = std::clamp(nb / (4 * threads), 1, 48);
    const int n_chunks = (nb + chunk_panels - 1) / chunk_panels;
    // Lock at shell granularity (nbas) rather than global AO granularity (nao)
    // because pocket flushes write whole (sh_i, sh_j) lower-triangle shell blocks.
    vector<omp_lock_t> shell_locks(build_matrix && threads > 1 ? nbas : 0);
    for (auto &lock : shell_locks) omp_init_lock(&lock);
    if (build_matrix) zero_lower_v(ns, nbas, ao_loc, vpairs, vs);

#pragma omp parallel reduction(+:totals[:3])
    {
        vector<double> work, shell_scratch, transpose_buf;
        // Each worker owns one narrow buffer. Both spins and both products
        // can read ao32 until the panel ends. The remaining space (packed)
        // holds a density band, then the transposed matrix bra once the
        // density is complete. The extra 16 floats allow 64-byte alignment.
        const size_t bra_size = build_matrix ? size_t((max_width + mr - 1) / mr * mr) * depth : 0;
        vector<float> narrow(ao32_size + std::max(band_size, bra_size) + 16);
        float *ao32 = align64(narrow.data());
        float *packed = ao32 + ao32_size;
        vector<int> ao_index(max_width), active_shells(nbas);
        vector<uint8_t> ao_bins(max_width);
        const int matrix_width = build_matrix ? max_width : 0;
        MatrixBuffer buf(build_matrix ? nao : 0, build_matrix ? nbas : 0);
        vector<int> splits(matrix_width), pocket_idx(matrix_width), perm(matrix_width);
        vector<uint8_t> raw_bins(matrix_width), cs_bins(matrix_width);
        // Each worker consumes a complete panel before moving to the next.
        const int ao_size = nc == mgga_nvars ? mgga_ao_stride : nc * B;
        vector<double> panel_buf(size_t(max_width) * ao_size + 8);
        double *ao = align64(panel_buf.data());

#pragma omp for schedule(dynamic, 1)
        for (int chunk = 0; chunk < n_chunks; ++chunk) {
            const int p0 = chunk * chunk_panels;
            const int p1 = std::min(nb, p0 + chunk_panels);

            if (build_matrix)
                prepare_matrix_buffer_layout(buf, p0, p1, nbas, ao_loc, mask, lowest.data(), vbins);
            if (!build_density && buf.cols == 0) continue;

            for (int panel = p0; panel < p1; ++panel) {
                const int active_nao = widths[panel];
                const int len = std::min(B, size - panel * B);
                const int count = ns * nc * B;
                const size_t off = size_t(panel) * count;
                if (active_nao == 0) {
                    // Empty panels still need defined density or XC history fields.
                    if (store_panel) {
                        static constexpr double zero_density[10 * B] = {};
                        store_panel(panel, 0, 0, ao, zero_density, fields);
                    } else if (build_density) {
                        std::fill_n(fields + off, count, 0.);
                    }
                    continue;
                }
                if (!build_density) {
                    const double *nw = fields + off;
                    double nz = 0.;
#pragma omp simd reduction(+:nz)
                    for (int i = 0; i < count; ++i) nz += std::abs(nw[i]);
                    if (nz == 0.) continue;
                }
                // Prepare one FP32 copy if either product could use it.
                // Matrix screening requires bra_width > cs_floor and the
                // density crossover below requires at least as many AOs.
                const int fp32_min = build_matrix ? cs_floor + 1 : 16 * lanes;
                float *values = !imbalanced && active_nao >= fp32_min ? ao32 : nullptr;
                eval_panel(panel, cart, nbas, atm, bas, env, ao_loc, coords,
                           mask, lowest.data(), active_shells.data(), ao_index.data(), ao_bins.data(),
                           ao, values, shell_scratch, nc);
                alignas(64) double wv[10 * B] = {};

                if (!build_density) {
                    std::copy_n(fields + off, count, wv);
                } else {
                    alignas(64) double den[10 * B] = {};
                    const AONorm *norms = nullptr;
                    double limit = 0;
                    // Small panels cannot amortize packing. GGA packs each
                    // spin separately. LDA and meta-GGA share a tile across
                    // spins. Passing this test enables split_depth, which
                    // still decides precision separately for each band.
                    if (!imbalanced && (nc == gga_nvars ? active_nao : active_nao * ns) >= 16 * lanes) {
                        auto record = reinterpret_cast<AONorm *>(stats) + offsets[panel];
                        norms = panel_norms(record, active_nao, ao, nc);
                        double w2 = 0;
                        for (int g = 0; g < len; ++g) {
                            double w = weights[panel * B + g];
                            w2 += w * w;
                        }
                        // Estimate per-band FP32 roundoff as sigma = u*A*D*S.
                        // A and S are L2 norms of the cached AO maxima over the
                        // output band and partner suffix. D is the largest screened
                        // DM row norm in the band across spins. Cauchy-Schwarz gives
                        // the row scale D*S. FP32 unit roundoff is u = 2^-24.
                        //
                        // Assume independent zero-mean errors across bands and
                        // points. With m = ceil(active_nao/band), pointwise variance is
                        // m*sigma^2 and this panel contributes m*sigma^2*w2 to
                        // electron-count variance, where w2 = sum_g weights[g]^2.
                        // Limit pointwise variance to tol^2 and allocate tol^2/nb
                        // of electron-count variance to each panel. The floor
                        // of 1 keeps small weights from relaxing the pointwise
                        // target. Neither constraint bounds XC matrix elements.
                        const int band = nc == gga_nvars ? density_band : density_cols / ns;
                        limit = fp_scale * fp_scale / (std::max(1., nb*w2) * ((active_nao + band - 1) / band));
                    }

                    const int group = (nc == gga_nvars) ? 1 : ns;
                    for (int spin = 0; spin < ns; spin += group) {
                        eval_panel_density(active_nao, nc, group, nao, dbins, threshold,
                                           ao_index.data(), ao_bins.data(), ao,
                                           dms.get() + spin * matrix_size,
                                           den + spin * nc * B, work, norms,
                                           limit, row_norm2.data(), values, packed);
                    }

                    if (build_matrix) {
                        alignas(64) double exc[B];
                        eval_weights(local_xc, lda, gga, mgga, nfn, xc, nvar, fac, ns, nc, len,
                                     den, weights + panel * B, exc, wv);
                        // Accumulate electron counts and energy before the panel goes cold.
                        for (int spin = 0; spin < ns; ++spin) {
                            double number = 0.0, energy = 0.0;
#pragma omp simd reduction(+:number, energy)
                            for (int g = 0; g < len; ++g) {
                                const double w = den[spin * nc * B + g] * weights[panel * B + g];
                                number += w;
                                energy += w * exc[g];
                            }
                            totals[spin] += number;
                            totals[2] += energy;
                        }

                        if (prev_wv) {
                            const double *pw = prev_wv + off;
                            double *nw = fields + off;
#pragma omp simd
                            for (int i = 0; i < count; ++i) {
                                const double cur = wv[i];
                                const double old = pw[i];
                                nw[i] = cur;
                                wv[i] = cur - old;
                            }
                        } else {
                            std::copy_n(wv, count, fields + off);
                        }
                    } else { // !build_matrix
                        if (store_panel) {
                            int panel_matrix_nao = 2 * ao_bins[0] >= vbins ? active_nao : 0;
                            while (panel_matrix_nao > 0 && ao_bins[panel_matrix_nao - 1] + ao_bins[0] < vbins)
                                --panel_matrix_nao;
                            store_panel(panel, panel_matrix_nao, active_nao, ao, den, fields);
                        } else {
                            std::copy_n(den, count, fields + off);
                        }
                    }
                }

                if (buf.cols == 0) continue;
                if (ns == 2 && nc != gga_nvars) {
                    eval_panel_matrix_uks(active_nao, nc, buf.rows, buf.cols, bins, vbins, scale, packed, matrix_limit,
                                          values, splits.data(),
                                          ao_index.data(), buf.ao_to_pocket.data(),
                                          buf.pocket_end.data(), pocket_idx.data(),
                                          perm.data(), raw_bins.data(), cs_bins.data(),
                                          ao_bins.data(), ao, wv,
                                          buf.vp, buf.storage, buf.zeroed_rows, buf.active_cols,
                                          transpose_buf, work);
                } else {
                    int prefix = 0, ldb = 0;
                    double *bra = nullptr;
                    for (int spin = 0; spin < ns; ++spin) {
                        eval_panel_matrix(active_nao, nc, buf.rows, buf.cols, bins, vbins, scale, packed, matrix_limit,
                                          values, splits.data(),
                                          ao_index.data(), buf.ao_to_pocket.data(),
                                          buf.pocket_end.data(), pocket_idx.data(),
                                          perm.data(), raw_bins.data(), cs_bins.data(),
                                          ao_bins.data(), ao, wv + spin * nc * B,
                                          buf.vp[spin], buf.storage[spin], buf.zeroed_rows[spin], buf.active_cols[spin],
                                          prefix, ldb, bra, transpose_buf, work);
                    }
                }
            }

            if (build_matrix)
                flush_matrix_buffer(buf, ns, nbas, ao_loc, vpairs, shell_locks, vs);
        }
    }
    if (build_matrix) {
        for (auto &lock : shell_locks) omp_destroy_lock(&lock);
        finish_v(ns, nbas, ao_loc, vpairs, vs, cache_v, prev_wv != nullptr);
    }
}

} // namespace DFT_SIMD
