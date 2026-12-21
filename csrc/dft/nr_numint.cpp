#include <algorithm>
#include <cmath>
#include <cstring>
#include <omp.h>
#include <cstdint>
#include <vector>
#include <memory>
#include <immintrin.h>
#include "gaussian.h"

#ifdef __AVX512F__
#include "numint_avx512.h"
#else
#include "numint_avx2.h"
#endif

namespace DFT_SIMD {

using std::vector;
constexpr int B = DFT_PANEL_SIZE;
// Four 64-point fields span 32 cache lines. One extra 64-byte line
// shifts successive AOs through more L1 sets during the density product.
constexpr int mgga_ao_stride = 4 * B + 8;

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
                       uint8_t *ao_bins, double *ao, vector<double> &scratch, int nc) {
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

    // SIMD runs across points in both layouts. Each field is B doubles.
    // GGA multiplies D by values alone, then reuses that product for the
    // gradient. Meta-GGA needs D times all four fields to form tau.
    //
    // nc   AO buffer order                ao_stride        field_stride
    // 1    [AO][point]                    B                0
    // 4    [field][AO][point]             B                nao * B
    // 5    [AO][field][point] + padding   mgga_ao_stride   B
    const int ao_stride = nc == 5 ? mgga_ao_stride : B;
    const int field_stride = nc == 1 ? 0 : (nc == 5 ? B : nao * B);
    int last_atom = -1;
    for (int i = 0; i < nshell; ++i) {
        const int shell = active_shells[i];
        const uint8_t bin = shell_bins[shell];
        int &offset = bin_offset[bin];
        double *dst = ao + offset * ao_stride;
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
    }
}

static inline double *align64(double *ptr) {
    return reinterpret_cast<double *>((uintptr_t(ptr) + 63) & ~uintptr_t(63));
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

// Use the weakest atom across both spins to tighten the density cutoff.
// Very uneven populations need the tighter cutoff and no coefficient
// trimming, since a small local density may result from cancellation.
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
// cache_v stores only vpairs-eligible lower-triangle entries (21-28% of nao^2
// on large sparse molecules). Updating cache_v in place while mirroring the
// lower triangle of vs to its upper triangle eliminates separate single-threaded
// v += prev_v and v.copy() passes in Python. Ineligible blocks are zeroed here
// because chunk flushes never touch them.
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

// Use LibXC's density floors for tails and nearly fully polarized panels.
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
            if (nc == 1) continue;
            const double gx = rho_s[B + g];
            const double gy = rho_s[2 * B + g];
            const double gz = rho_s[3 * B + g];
            sigma[g * nsigma + 2 * s] = gx * gx + gy * gy + gz * gz;
            if (nc == 5) tau[g * ns + s] = rho_s[4 * B + g];
        }
    }
    if (nc != 1 && ns == 2) {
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
    // Block      exc   vrho    vsigma      vtau (nc == 5)
    // RKS        1     1       1           1
    // UKS        1     a,b     aa,ab,bb    a,b
    alignas(64) double raw[8 * B] = {}, buf[8 * B];
    // A declined panel uses LibXC for all its components.
    if (local_xc == LocalXC::R2SCAN) {
        if (r2scan(B, density, sigma, tau, raw, ns)) nfn = 0;
    } else if (local_xc != LocalXC::LibXC && use_local_gga(density, ns)) {
        if (local_xc == LocalXC::B3LYP)
            b3lyp(B, density, sigma, raw, ns);
        else
            pbe(B, local_xc == LocalXC::PBE0 ? 0.75 : 1.0, density, sigma, raw, ns);
        nfn = 0;
    }
    for (int i = 0; i < nfn; ++i) {
        double *vrho = buf + B;
        double *vsigma = vrho + ns * B;
        double *vtau = vsigma + nsigma * B;
        if (nvar[i] == 5) {
            mgga(xc[i], B, density, sigma, density, tau, buf, vrho, vsigma, lapl, vtau);
        } else if (nvar[i] == 4) {
            gga(xc[i], B, density, sigma, buf, vrho, vsigma);
        } else {
            lda(xc[i], B, density, buf, vrho);
        }
        const int nfields = 1 + ns + (nvar[i] >= 4 ? nsigma : 0) + (nvar[i] == 5 ? ns : 0);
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
            if (nc == 1) continue;
            // Differentiating grad_s . grad_s gives 2*grad_s. The mixed
            // invariant grad_a . grad_b contributes the opposite gradient once.
            const double vs_same = 2.0 * vsigma[g * nsigma + 2 * s];
            for (int c = 1; c <= 3; ++c) {
                double grad = vs_same * rho_s[c * B + g];
                if (ns == 2) grad += vsigma[3 * g + 1] * rho_other[c * B + g];
                out[c * B + g] = wg * grad;
            }
            if (nc == 5) out[4 * B + g] = wg * vtau[g * ns + s];
        }
    }
}

// Each update broadcasts a scalar from b across contiguous lanes of a.
// The same register tile serves two products by changing what a lane means.
//
// Product            Lane          Output column    Reduction (depth)
// density_product    grid point    output AO        partner AOs
// matrix_tile        bra AO        ket AO           fields * B points
//
// reflect reuses an off-diagonal D band in the opposite orientation.
// Its destination already contains the direct product from an earlier band.
constexpr int mr = rows * lanes;

template <bool reflect = false, int nr = rows, int nc = cols>
__attribute__((always_inline)) static inline void contract_tile(
        int depth, const double *__restrict__ a, int lda,
        const double *__restrict__ b, int ldb, double *__restrict__ v, int ldv) {
    Vec sum[nc][nr] = {};
    if constexpr (reflect && preload_reflected) {
#pragma GCC unroll 12
        for (int i = 0; i < nc; ++i)
#pragma GCC unroll 4
            for (int j = 0; j < nr; ++j)
                sum[i][j] = loadv(v + i * ldv + j * lanes);
    }
#pragma GCC unroll 2
    for (int k = 0; k < depth; ++k) {
        Vec x[nr];
#pragma GCC unroll 4
        for (int j = 0; j < nr; ++j) x[j] = loadv(a + size_t(k) * lda + lanes * j);
#pragma GCC unroll 12
        for (int i = 0; i < nc; ++i) {
            const double y = b[reflect ? k * ldb + i : i * ldb + k];
#pragma GCC unroll 4
            for (int j = 0; j < nr; ++j) sum[i][j] += x[j] * y;
        }
    }
#pragma GCC unroll 12
    for (int i = 0; i < nc; ++i) {
#pragma GCC unroll 4
        for (int j = 0; j < nr; ++j) {
            double *dst = v + i * ldv + j * lanes;
            Vec x = sum[i][j];
            if constexpr (reflect && !preload_reflected) x += loadv(dst);
            storev(dst, x);
        }
    }
}

template <int depth>
__attribute__((noinline)) static void matrix_tile(const double *a, int lda, const double *b,
                                                  double *v, int ldv, int left) {
    if (left <= lanes)
        contract_tile<false, 1>(depth, a, lda, b, depth, v, ldv);
    else if (rows == 3 && left <= 2 * lanes)
        contract_tile<false, 2>(depth, a, lda, b, depth, v, ldv);
    else
        contract_tile(depth, a, lda, b, depth, v, ldv);
}

static inline int padded_cols(int n) {
    return (n + cols - 1) / cols * cols;
}

// Each density tile produces six columns. A 24-row GGA band shares
// packing work across four tiles. LDA and meta-GGA reduce one tile immediately,
// so UKS fits three AO rows from each spin in those same six columns.
constexpr int dc = 6;
constexpr int dm_rows = lanes / 2;
constexpr int density_band = 24;
static_assert(density_band % dc == 0); // Only the last band needs edge padding.

static inline int padded_d(int n) {
    return (n + dc - 1) / dc * dc;
}

template <int m, bool reflect = false>
__attribute__((always_inline)) static inline void density_product(
        int k, const double *a, const double *d, int ldd, double *out) {
    constexpr int lda = (m == B) ? B : mgga_ao_stride;
    for (int g = 0; g < m; g += lanes * dm_rows) {
        contract_tile<reflect, dm_rows, dc>(k, a + g, lda, d, ldd, out + g, m);
    }
}

// Sorted bins give a staircase of admissible pairs. Shrink j until ao_bins[j - 1]
// pairs with ao_bins[row] at or above the pair-bin cutoff.
static inline int shrink_limit(const uint8_t *ao_bins, int bins, int row, int j) {
    const int need = bins - ao_bins[row];
    while (j > 0 && ao_bins[j - 1] < need) --j;
    return j;
}

static bool has_negative_density(const double *den, int ns, int nc) {
    for (int spin = 0; spin < ns; ++spin) {
        const double *rho = den + spin * nc * B;
        if (any_negative(rho) || (nc == 5 && any_negative(rho + 4 * B)))
            return true;
    }
    return false;
}

// Pack a horizontal band [i0, i0 + width) of the density matrix into tile,
// trimming negligible coefficients on pass 0 and halving the diagonal block
// for LDA and meta-GGA. Returns the maximum active column extent across the band.
static int pack_density_band(int i0, int width, int ld, int &end, int before,
                             int nc, int group, int nao, int bins, bool trim,
                             const double *threshold, const int *ao_index,
                             const uint8_t *ao_bins, const double *dm, double *tile) {
    int max_extent = 0;
    for (int u = 0; u < group; ++u) {
        int extent = 0;
        end = before;
        const double *dm_u = dm + size_t(u) * nao * nao;
        auto row_end = [&](int row_idx, const double *row) {
            end = shrink_limit(ao_bins, bins, row_idx, end);
            int stop = std::min(end, ld);
            if (trim) {
                while (stop > extent &&
                       std::abs(row[ao_index[stop - 1]]) <
                       threshold[ao_bins[row_idx] + ao_bins[stop - 1]]) {
                    --stop;
                }
            }
            extent = std::max(extent, stop);
            return stop;
        };

        for (int i = i0; i < i0 + width; ++i) {
            const double *row = dm_u + size_t(ao_index[i]) * nao;
            const int stop = row_end(i, row);
            double *dst = tile + (u * width + i - i0) * ld;
            const int mid = (nc == 4) ? stop : std::min(i0, stop);
            // Pair independent indexed loads into contiguous stores.
            int j = 0;
            if (nc == 4 && i + 1 < i0 + width) {
                // Reuse the index loads across adjacent rows.
                ++i;
                const double *other = dm_u + size_t(ao_index[i]) * nao;
                const int second = row_end(i, other);
                const int common = std::min(stop, second);
                for (; j + 1 < common; j += 2) {
                    const int x = ao_index[j], y = ao_index[j + 1];
                    _mm_storeu_pd(dst + j, _mm_set_pd(row[y], row[x]));
                    _mm_storeu_pd(dst + ld + j, _mm_set_pd(other[y], other[x]));
                }
                for (int h = j; h < second; ++h) dst[ld + h] = other[ao_index[h]];
                std::fill(dst + ld + second, dst + 2 * ld, 0.0);
            }
            for (; j + 3 < mid; j += 4) {
                _mm_storeu_pd(dst + j, _mm_set_pd(row[ao_index[j + 1]], row[ao_index[j]]));
                _mm_storeu_pd(dst + j + 2, _mm_set_pd(row[ao_index[j + 3]], row[ao_index[j + 2]]));
            }
            for (; j < mid; ++j) dst[j] = row[ao_index[j]];
            for (int h = mid; h < stop; ++h) dst[h] = 0.5 * row[ao_index[h]];
            std::fill(dst + stop, dst + ld, 0.0);
        }
        max_extent = std::max(max_extent, extent);
    }
    return max_extent;
}

// Form rho and, when requested, its gradient and tau. GGA handles one spin
// at a time. LDA and meta-GGA reduce both spins in the same density tile.
static void eval_panel_density(int n, int nc, int group, int nao, int bins, bool trim,
                               const double *threshold, const int *ao_index,
                               const uint8_t *ao_bins, const double *ao, const double *dm,
                               double *rho_out, vector<double> &work) {
    constexpr int fields = 4 * B;
    const int stride = n * B;
    const int count = (nc == 5) ? 4 : 1;
    const int band = (nc == 4) ? density_band : dc / group;
    const size_t tile_size = size_t(band) * padded_d(n) * group;
    const int step = (nc == 4 ? padded_d(n) : group * band) * B;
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
        if (nc == 4 && ld < i0) ld = padded_d(ld);

        const int k = pack_density_band(i0, width, ld, end, before, nc, group, nao, bins,
                                        trim, threshold, ao_index, ao_bins, dm, tile);
        if (!k) {
            // Reflected GGA terms from later bands still add into tmp.
            if (nc == 4) std::fill_n(tmp + i0 * B, width * B, 0.0);
            continue;
        }
        if (width < band)
            std::fill(tile + width * group * ld, tile + padded_d(width * group) * ld, 0.0);

        if (nc == 1) {
            // rho = 2 * phi^T L phi for the same triangular L as meta-GGA.
            density_product<B>(k, ao, tile, ld, tmp);
            for (int u = 0; u < group; ++u) {
                for (int i = 0; i < width; ++i) {
                    const double *a = ao + (i0 + i) * B;
                    const double *t = tmp + (u * width + i) * B;
#pragma omp simd
                    for (int g = 0; g < B; ++g)
                        rho_out[u * B + g] += a[g] * t[g];
                }
            }
        } else if (nc == 5) {
            // For symmetric D, the packed L has full lower off-diagonal blocks
            // and half the diagonal blocks, so D = L + L^T. Contracting L alone
            // gives half of rho and grad rho, but exactly tau because its
            // definition includes 1/2.
            density_product<fields>(k, ao, tile, ld, tmp);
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
            int depth = k;
            for (int i = 0; i < width; i += dc) {
                // Later tiles cannot extend beyond their strongest row.
                depth = shrink_limit(ao_bins, bins, i0 + i, depth);
                density_product<B>(depth, ao, tile + i * ld, ld, tmp + (i0 + i) * B);
            }
            const int left = std::min(i0, k);
            int last = i0 + width;
            for (int j = 0; j < left; j += dc) {
                // A preceding AO can meet only a prefix of this band.
                last = shrink_limit(ao_bins, bins, j, last);
                density_product<B, true>(last - i0, ao + i0 * B, tile + j, ld, tmp + j * B);
            }
        }
    }

    if (nc != 4) {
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

// Map a pointwise Cauchy-Schwarz squared norm s2 = S_r^2 to a byte bin in
// [0, 255] that strictly upper-bounds grid_bins + 0.5 * ln(4.5 * s2) * scale.
//
// Constants:
// - 1e-300: guards against IEEE-754 subnormals when extracting the biased exponent.
// - 0.6931471805599453 = ln(2) and 0.3068528194400547 = 1 - ln(2):
//   For f = 1 + m in [1, 2), ln(1 + m) <= m - (1 - ln 2) * m^2 is a strict
//   concave upper bound (exact at m = 0, 1; max excess < 0.015), avoiding libm
//   log() while guaranteeing we never under-bin an orbital.
// - 1.5040773967762742 = ln(4.5): heuristic 4.5x pair safety factor on S_i * S_j.
//   Without it (1.0x), coherent summation of discarded tail contributions across
//   50,551 full-grid panels on taxol/def2-TZVP PBE reached 1.03e-10; 4.5x keeps
//   full-grid errors below 2e-11 while clamping against ao_bins preserves all
//   rectangular V_pocket bounds.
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

static void weight_ket(int nc, int stride, const double *wv, const double *ao_base,
                       double *weighted, int width, const int *perm = nullptr) {
    const int ao_step = (nc == 5) ? mgga_ao_stride : B;
    for (int c = 0; c < width; ++c) {
        const int r = perm ? perm[c] : c;
        const double *ket = ao_base + size_t(r) * ao_step;
        if (nc == 1) {
            double *dst = weighted + c * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) dst[g] = wv[g] * ket[g];
        } else if (nc == 5) {
            double *dst = weighted + c * 4 * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const double val = ket[g];
                const double gx = ket[B + g];
                const double gy = ket[2 * B + g];
                const double gz = ket[3 * B + g];
                const double wt = 0.5 * wv[4 * B + g];
                dst[g]         = wv[g] * val + wv[B + g] * gx + wv[2 * B + g] * gy + wv[3 * B + g] * gz;
                dst[B + g]     = wt * gx + wv[B + g] * val;
                dst[2 * B + g] = wt * gy + wv[2 * B + g] * val;
                dst[3 * B + g] = wt * gz + wv[3 * B + g] * val;
            }
        } else {
            double *dst = weighted + c * 2 * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                dst[B + g] = ket[g];
                dst[g] = 0.5 * wv[g] * ket[g]
                       + wv[B + g] * ket[stride + g]
                       + wv[2 * B + g] * ket[2 * stride + g]
                       + wv[3 * B + g] * ket[3 * stride + g];
            }
        }
    }
}

// Weight two UKS spin channels simultaneously for LDA (nc == 1) or meta-GGA (nc == 5)
// so AO values and gradients are loaded once into registers for both weighted kets.
static void weight_ket_uks(int nc, const double *wv0, const double *wv1, const double *ao_base,
                           double *w_dst0, double *w_dst1, int w0, int w1,
                           const int *perm = nullptr) {
    const int common = std::min(w0, w1);
    const int ao_step = (nc == 5) ? mgga_ao_stride : B;
    const int depth = (nc == 5) ? 4 * B : B;
    for (int c = 0; c < common; ++c) {
        const int r = perm ? perm[c] : c;
        const double *k = ao_base + size_t(r) * ao_step;
        if (nc == 1) {
            double *d0 = w_dst0 + c * B, *d1 = w_dst1 + c * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const double val = k[g];
                d0[g] = wv0[g] * val;
                d1[g] = wv1[g] * val;
            }
        } else {
            double *d0 = w_dst0 + c * 4 * B, *d1 = w_dst1 + c * 4 * B;
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const double val = k[g];
                const double gx = k[B + g];
                const double gy = k[2 * B + g];
                const double gz = k[3 * B + g];
                const double wt0 = 0.5 * wv0[4 * B + g];
                const double wt1 = 0.5 * wv1[4 * B + g];
                d0[g]         = wv0[g] * val + wv0[B + g] * gx + wv0[2 * B + g] * gy + wv0[3 * B + g] * gz;
                d0[B + g]     = wt0 * gx + wv0[B + g] * val;
                d0[2 * B + g] = wt0 * gy + wv0[2 * B + g] * val;
                d0[3 * B + g] = wt0 * gz + wv0[3 * B + g] * val;
                d1[g]         = wv1[g] * val + wv1[B + g] * gx + wv1[2 * B + g] * gy + wv1[3 * B + g] * gz;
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
    if (!bra_act || !n_act) return;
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
// GGA (nc == 4) is excluded because its second bra field h_i is spin-dependent
// (fusing GGA UKS saved <0.2% overall for +16 KB binary size).
//
// Returns true if the panel is handled (including when both spins screen to
// zero); returns false if exactly one spin is active so the caller falls back
// to single-spin eval_panel_matrix with full cols tile width.
static bool eval_panel_matrix_uks(int n, int nc, int pocket_rows, int pocket_cols,
                                  int grid_bins, int base_bins, double scale,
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
    const int depth = (nc == 1) ? B : fields;

    double mag[2] = {0.0, 0.0};
    for (int s = 0; s < 2; ++s) {
        const double *wvs = wv + s * nc * B;
        double m = 0.0;
#pragma omp simd reduction(+:m)
        for (int g = 0; g < B; ++g) {
            if (nc == 1) {
                m += std::abs(wvs[g]);
            } else {
                m += std::abs(wvs[g]) + 2.0 * (std::abs(wvs[B + g]) + std::abs(wvs[2 * B + g])
                                             + std::abs(wvs[3 * B + g])) + 1.5 * std::abs(wvs[4 * B + g]);
            }
        }
        mag[s] = m;
    }
    if (mag[0] == 0.0 && mag[1] == 0.0) return true;
    if (mag[0] == 0.0 || mag[1] == 0.0) return false;

    int bins_s[2], bra_w[2] = {0, 0}, n_s[2] = {n, n};
    for (int s = 0; s < 2; ++s) {
        bins_s[s] = base_bins + (mag[s] < 1.0 ? int(-scale * std::log(mag[s])) : 0);
        while (bra_w[s] < n && 2 * ao_bins[bra_w[s]] >= bins_s[s]) ++bra_w[s];
        if (bra_w[s]) {
            while (ao_bins[n_s[s] - 1] + ao_bins[0] < bins_s[s]) --n_s[s];
        }
    }
    if (!bra_w[0] && !bra_w[1]) return true;
    if (!bra_w[0] || !bra_w[1]) return false;

    int n_max = std::max(n_s[0], n_s[1]);
    // Empirical crossover for pointwise Cauchy-Schwarz screening:
    //   init_max_bra <= 2*mr: at most 2 bra tiles, so norm + sort costs more than it saves.
    //   init_max_bra > cs_min_bra (72 on AVX-512, 48 on AVX2) or small mag (< 1e-2, e.g.
    //   incremental updates where delta-wv peaks locally): skipping 13-39% of contractions
    //   pays back the norm pass.
    constexpr int cs_min_bra = (mr == 24) ? 72 : 48;
    const int init_max_bra = std::max(bra_w[0], bra_w[1]);
    const bool use_cs = scale > 0.0 && init_max_bra > 2 * mr &&
                        (init_max_bra > cs_min_bra || std::min(mag[0], mag[1]) < 1e-2);
    const uint8_t *act_bins = ao_bins;
    const int *act_perm = nullptr;

    if (use_cs) {
        const double *wv0 = wv, *wv1 = wv + nc * B;
        // Clamp CS bins to the mag-adjusted radial label limit so the 4.5x CS
        // safety factor never resurrects orbitals already excluded by ao_bins
        // (preserving bw_cs <= bra_w, n_cs <= n_s, and V_pocket column bounds).
        const int mag_shift0 = (bins_s[0] - base_bins) / 2;
        const int mag_shift1 = (bins_s[1] - base_bins) / 2;
        const int tail_cap = (base_bins - 1) / 2;
        auto cap0 = [&](int r, uint8_t cs) -> uint8_t {
            if (r >= n_s[0]) return 0;
            const int lim = std::min(int(ao_bins[r]) - mag_shift0, r < bra_w[0] ? 255 : tail_cap);
            return lim <= 0 ? 0 : std::min<uint8_t>(uint8_t(lim), cs);
        };
        auto cap1 = [&](int r, uint8_t cs) -> uint8_t {
            if (r >= n_s[1]) return 0;
            const int lim = std::min(int(ao_bins[r]) - mag_shift1, r < bra_w[1] ? 255 : tail_cap);
            return lim <= 0 ? 0 : std::min<uint8_t>(uint8_t(lim), cs);
        };
        int bin_cnt[256] = {};
        int max_cbin = 0;
        if (nc == 1) {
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
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        } else {
            // 4D pointwise Cauchy-Schwarz: |dV_ij(g)| <= |wv0||phi_i||phi_j|
            // + |q|(|phi_i||grad_j| + |grad_i||phi_j|) + 0.5|wv4||grad_i||grad_j|,
            // bounded by sqrt((|wv0|+|q|)phi_i^2 + (0.5|wv4|+|q|)grad_i^2) * (..._j).
            alignas(64) double c0a[B], cga[B], c0b[B], cgb[B];
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const double qa = std::sqrt(wv0[B + g] * wv0[B + g] + wv0[2 * B + g] * wv0[2 * B + g]
                                          + wv0[3 * B + g] * wv0[3 * B + g]);
                c0a[g] = std::abs(wv0[g]) + qa;
                cga[g] = 0.5 * std::abs(wv0[4 * B + g]) + qa;
                const double qb = std::sqrt(wv1[B + g] * wv1[B + g] + wv1[2 * B + g] * wv1[2 * B + g]
                                          + wv1[3 * B + g] * wv1[3 * B + g]);
                c0b[g] = std::abs(wv1[g]) + qb;
                cgb[g] = 0.5 * std::abs(wv1[4 * B + g]) + qb;
            }
            for (int r = 0; r < n_max; ++r) {
                const double *k = ao + size_t(r) * mgga_ao_stride;
                Vec a0 = {}, a1 = {};
                for (int g = 0; g < B; g += lanes) {
                    const Vec val = loadv(k + g);
                    const Vec gx = loadv(k + B + g);
                    const Vec gy = loadv(k + 2 * B + g);
                    const Vec gz = loadv(k + 3 * B + g);
                    const Vec v2 = val * val;
                    const Vec g2 = gx * gx + gy * gy + gz * gz;
                    a0 += loadv(c0a + g) * v2 + loadv(cga + g) * g2;
                    a1 += loadv(c0b + g) * v2 + loadv(cgb + g) * g2;
                }
                const uint8_t b0 = (r < n_s[0]) ? cap0(r, cs_score_bin(hsum(a0), grid_bins, scale)) : 0;
                const uint8_t b1 = (r < n_s[1]) ? cap1(r, cs_score_bin(hsum(a1), grid_bins, scale)) : 0;
                const uint8_t b = std::max(b0, b1);
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        }
        if (2 * max_cbin < base_bins) return true;
        const int min_cbin = std::max(1, base_bins - max_cbin);
        int n_cs = 0, bw_cs = 0;
        for (int b = max_cbin; b >= min_cbin; --b) {
            const int c = bin_cnt[b];
            bin_cnt[b] = n_cs;
            n_cs += c;
            if (2 * b >= base_bins) bw_cs = n_cs;
        }
        if (!bw_cs) return true;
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
    if (nc == 5) {
        for (int j = 0; j < max_bra; j += mr)
            transpose_ao(std::min(mr, max_bra - j), fields,
                         act_perm ? ao : ao + j * mgga_ao_stride, bra + j * fields,
                         mr, mgga_ao_stride, act_perm ? act_perm + j : nullptr);
    } else {
        for (int j = 0; j < max_bra; j += mr)
            transpose_ao(std::min(mr, max_bra - j), B,
                         act_perm ? ao : ao + j * B, bra + j * depth,
                         mr, B, act_perm ? act_perm + j : nullptr);
    }

    const int ldv = ldb;
    const size_t tile_size = size_t(cols) * ldv;
    const size_t work_size = tile_size + size_t(cols) * depth + 16;
    if (work.size() < work_size) work.resize(work_size);
    double *block = align64(work.data());
    double *weighted = align64(block + tile_size);

    int end_s[2] = {bra_w[0], bra_w[1]};
    const int ao_step = (nc == 5) ? mgga_ao_stride : B;
    for (int i0 = 0; i0 < n_max; ) {
        int w_s[2], k_s[2];
        for (int s = 0; s < 2; ++s) {
            w_s[s] = std::max(0, std::min(half_cols, n_s[s] - i0));
            k_s[s] = !w_s[s] ? 0 : ((i0 < bra_w[s]) ? std::min(bra_w[s], i0 + w_s[s])
                                                     : shrink_limit(act_bins, bins_s[s], i0, end_s[s]));
        }
        if (!k_s[0] && !k_s[1]) break;

        if (k_s[0] && k_s[1]) {
            weight_ket_uks(nc, wv, wv + nc * B, act_perm ? ao : ao + i0 * ao_step,
                           weighted, weighted + half_cols * depth, w_s[0], w_s[1],
                           act_perm ? act_perm + i0 : nullptr);
            if (w_s[0] < half_cols)
                std::fill(weighted + w_s[0] * depth, weighted + half_cols * depth, 0.0);
            if (w_s[1] < half_cols)
                std::fill(weighted + (half_cols + w_s[1]) * depth, weighted + cols * depth, 0.0);

            const int k_max = std::max(k_s[0], k_s[1]);
            if (nc == 1) {
                for (int j = 0; j < k_max; j += mr)
                    matrix_tile<B>(bra + j * B, mr, weighted, block + j, ldv, k_max - j);
            } else {
                for (int j = 0; j < k_max; j += mr)
                    matrix_tile<fields>(bra + j * fields, mr, weighted, block + j, ldv, k_max - j);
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
            // Only one spin remains active in the far tail: advance full cols width for it.
            const int s = k_s[0] ? 0 : 1;
            const int width = std::min(cols, n_s[s] - i0);
            const int k = (i0 < bra_w[s]) ? std::min(bra_w[s], i0 + width)
                                          : shrink_limit(act_bins, bins_s[s], i0, end_s[s]);
            if (!k) break;
            weight_ket(nc, 0, wv + s * nc * B, act_perm ? ao : ao + i0 * ao_step,
                       weighted, width, act_perm ? act_perm + i0 : nullptr);
            std::fill(weighted + width * depth, weighted + cols * depth, 0.0);
            if (nc == 1) {
                for (int j = 0; j < k; j += mr)
                    matrix_tile<B>(bra + j * B, mr, weighted, block + j, ldv, k - j);
            } else {
                for (int j = 0; j < k; j += mr)
                    matrix_tile<fields>(bra + j * fields, mr, weighted, block + j, ldv, k - j);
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
    return true;
}

// Contract the weighted XC derivatives with the AO panel for one spin channel
// using pointwise bilinear Cauchy-Schwarz screening, and scatter the local lower
// triangle into the chunk's rectangular pocket matrix v (pocket_rows x pocket_cols).
static bool eval_panel_matrix(int n, int nc, int pocket_rows, int pocket_cols,
                              int grid_bins, int base_bins, double scale,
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
        if (nc == 1) {
            mag += std::abs(wv[g]);
        } else {
            mag += std::abs(wv[g]) + 2.0 * (std::abs(wv[B + g]) + std::abs(wv[2 * B + g])
                                          + std::abs(wv[3 * B + g]));
        }
    }
    if (nc == 5) {
#pragma omp simd reduction(+:mag)
        for (int g = 0; g < B; ++g) mag += 1.5 * std::abs(wv[4 * B + g]);
    }
    if (mag == 0.0) return false;

    int bins = base_bins;
    if (mag < 1.0) bins += int(-scale * std::log(mag));
    int bra_width = 0;
    while (bra_width < n && 2 * ao_bins[bra_width] >= bins) ++bra_width;
    if (!bra_width) return false;
    while (ao_bins[n - 1] + ao_bins[0] < bins) --n;

    const int depth = (nc == 1) ? B : (nc == 5 ? fields : 2 * B);
    // GGA uses a higher bra threshold (120/80 vs 72/48) because its CS norm pass
    // also computes and writes h_all (n * B doubles) before contracting.
    const int cs_min_bra = (nc == 4) ? ((mr == 24) ? 120 : 80) : ((mr == 24) ? 72 : 48);
    const bool use_cs = scale > 0.0 && bra_width > 2 * mr && (bra_width > cs_min_bra || mag < 1e-2);
    const uint8_t *act_bins = ao_bins;
    const int *act_perm = nullptr;
    double *h_all = nullptr;
    size_t h_size = 0;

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
        if (nc == 4) {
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
                const double q = std::sqrt(wv[B + g] * wv[B + g] + wv[2 * B + g] * wv[2 * B + g]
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
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        } else if (nc == 1) {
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
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        } else {
            alignas(64) double c0[B], cg[B];
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const double q = std::sqrt(wv[B + g] * wv[B + g] + wv[2 * B + g] * wv[2 * B + g]
                                         + wv[3 * B + g] * wv[3 * B + g]);
                c0[g] = std::abs(wv[g]) + q;
                cg[g] = 0.5 * std::abs(wv[4 * B + g]) + q;
            }
            for (int r = 0; r < n; ++r) {
                const double *k = ao + size_t(r) * mgga_ao_stride;
                Vec acc = {};
                for (int g = 0; g < B; g += lanes) {
                    const Vec val = loadv(k + g);
                    const Vec gx = loadv(k + B + g);
                    const Vec gy = loadv(k + 2 * B + g);
                    const Vec gz = loadv(k + 3 * B + g);
                    acc += loadv(c0 + g) * (val * val)
                         + loadv(cg + g) * (gx * gx + gy * gy + gz * gz);
                }
                const uint8_t b = cap_bin(r, cs_score_bin(hsum(acc), grid_bins, scale));
                raw_bins[r] = b;
                bin_cnt[b]++;
                if (b > max_cbin) max_cbin = b;
            }
        }
        if (2 * max_cbin < base_bins) return false;
        const int min_cbin = std::max(1, base_bins - max_cbin);
        int n_cs = 0, bw_cs = 0;
        for (int b = max_cbin; b >= min_cbin; --b) {
            const int c = bin_cnt[b];
            bin_cnt[b] = n_cs;
            n_cs += c;
            if (2 * b >= base_bins) bw_cs = n_cs;
        }
        if (!bw_cs) return false;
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

    if (act_perm) {
        prefix = 0;
        ldb = (bra_width + mr - 1) / mr * mr;
        const size_t len = size_t(ldb) * depth + 8;
        if (transpose_buf.size() < len) transpose_buf.resize(len);
        bra = align64(transpose_buf.data());
        if (nc == 5) {
            for (int j = 0; j < bra_width; j += mr)
                transpose_ao(std::min(mr, bra_width - j), fields,
                             ao, bra + j * fields, mr, mgga_ao_stride, act_perm + j);
        } else {
            for (int j = 0; j < bra_width; j += mr)
                transpose_ao(std::min(mr, bra_width - j), B,
                             ao, bra + j * depth, mr, B, act_perm + j);
        }
    } else if (bra_width > prefix) {
        prefix = bra_width;
        ldb = (bra_width + mr - 1) / mr * mr;
        const size_t len = size_t(ldb) * depth + 8;
        if (transpose_buf.size() < len) transpose_buf.resize(len);
        bra = align64(transpose_buf.data());
        if (nc == 5) {
            for (int j = 0; j < bra_width; j += mr)
                transpose_ao(std::min(mr, bra_width - j), fields,
                             ao + j * mgga_ao_stride, bra + j * fields, mr, mgga_ao_stride);
        } else {
            for (int j = 0; j < bra_width; j += mr)
                transpose_ao(std::min(mr, bra_width - j), B,
                             ao + j * B, bra + j * depth, mr);
        }
    }

    const int cached_kets = (nc == 4 && !act_perm) ? std::min(n, padded_cols(bra_width)) : 0;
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

    if (nc == 4) {
        if (h_all) {
            for (int j = 0; j < bra_width; j += mr)
                transpose_ao(std::min(mr, bra_width - j), B, h_all,
                             bra + (2 * j + mr) * B, mr, B, act_perm + j);
        } else {
            weight_ket(nc, stride, wv, ao, tmp, cached_kets);
            for (int j = 0; j < bra_width; j += mr)
                transpose_ao(std::min(mr, bra_width - j), B, tmp + 2 * j * B,
                             bra + (2 * j + mr) * B, mr, 2 * B);
        }
    }

    int end = bra_width;
    const int ao_step = (nc == 5) ? mgga_ao_stride : B;
    for (int i0 = 0; i0 < n; i0 += cols) {
        const int width = std::min(cols, n - i0);
        const int k = (i0 < bra_width) ? std::min(bra_width, i0 + width)
                                       : shrink_limit(act_bins, bins, i0, end);
        if (!k) break;

        double *weighted = tmp;
        if (h_all) {
            for (int i = 0; i < width; ++i) {
                const int r = act_perm[i0 + i];
                std::copy_n(h_all + size_t(r) * B, B, weighted + 2 * i * B);
                std::copy_n(ao + size_t(r) * B, B, weighted + (2 * i + 1) * B);
            }
        } else if (i0 < cached_kets) {
            weighted += i0 * 2 * B;
        } else {
            weight_ket(nc, stride, wv, act_perm ? ao : ao + i0 * ao_step,
                       weighted, width, act_perm ? act_perm + i0 : nullptr);
        }
        std::fill(weighted + width * depth, weighted + cols * depth, 0.0);
        if (nc == 1) {
            for (int j = 0; j < k; j += mr)
                matrix_tile<B>(bra + j * B, mr, weighted, block + j, ldv, k - j);
        } else if (nc == 5) {
            for (int j = 0; j < k; j += mr)
                matrix_tile<fields>(bra + j * fields, mr, weighted, block + j, ldv, k - j);
        } else {
            for (int j = 0; j < k; j += mr)
                matrix_tile<2 * B>(bra + 2 * j * B, mr, weighted, block + j, ldv, k - j);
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
    return true;
}

// Integrate the current density matrices over nb panels of B points.
// Arrays use C order. ns is 1 for RKS or 2 for UKS. nc counts density
// fields (rho for LDA, plus dx, dy, dz for GGA, plus tau for meta-GGA).
//
// Grid and screening inputs
//   coords[nb][3][B]    Cartesian coordinates in bohr, padded to full panels
//   weights[size]       Quadrature weights for the unpadded points
//   mask[nb][nbas]      Shell bins from screen_panels
//   overlap, vpairs     Shell-pair overlap estimates and static XC mask
//   bins                Logarithmic screening bins per grid cutoff interval
//   grid_cutoff, cutoff Grid and density screening thresholds
//
// Basis and functional inputs
//   atm, bas, env       libcint atom, shell and numerical data
//   ao_loc[nbas+1]      Shell offsets into the nao global AOs
//   cart                Nonzero for Cartesian AOs, zero for real spherical AOs
//   dms[ns][nao][nao]   Real symmetric matrices before shell-pair masking
//   local_xc            Native functional or LibXC
//   xc, nvar, fac       nfn LibXC handles, field counts and mixing factors
//   lda, gga, mgga      LibXC callbacks selected by nvar (1, 4 or 5)
//
// Outputs and incremental history
//   totals[3]           Accumulate electron counts in slots 0..ns-1 and
//                       total semilocal XC energy in slot 2
//   vs[ns][nao][nao]    Uninitialized output buffer for the full symmetric XC matrices
//   cache_v[ns][nao^2]  Stores vpairs-eligible lower-triangle XC entries across incremental calls
//   prev_wv, next_wv    [nb][ns][nc][B] weighted XC derivatives (may alias for in-place update)
void integrate(
        int ns, int nc, int cart, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm, double *vs,
        int size, const double *coords, const double *weights, const uint8_t *mask,
        const double *overlap, const uint8_t *vpairs, int bins, double grid_cutoff,
        double cutoff, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, double *totals, double *cache_v,
        const double *prev_wv, double *next_wv) {
    const int nb = (size + B - 1) / B;
    const int nao = ao_loc[nbas];
    const size_t matrix_size = size_t(nao) * nao;
    const size_t spin_size = ns * matrix_size;
    std::unique_ptr<double[]> dms(new double[spin_size]);
    double max_dm;
    bool imbalanced;
    const double dcut = screen_density(ns, nbas, bas, ao_loc, dm, overlap, cutoff,
                                       dms.get(), max_dm, imbalanced);

    // A product of two AO amplitudes adds their logarithmic labels.
    // Large coefficients can rescue a pair below the nominal density cutoff.
    const double bin_scale = -bins / std::log(std::min(grid_cutoff, .1));
    auto pair_bins = [&](double tol) {
        return 2 * bins - int(bins * std::log(tol) / std::log(grid_cutoff));
    };
    const int dbins = pair_bins(dcut) - int(std::ceil(bin_scale * std::log(max_dm)));
    const int vbins = pair_bins(grid_cutoff * 100);
    const double scale = imbalanced ? 0. : bin_scale;
    vector<int> widths(nb), lowest(nb);
    panel_widths(nb, nbas, std::min(dbins, vbins), ao_loc, mask, lowest.data(), widths.data());
    const int max_width = *std::max_element(widths.begin(), widths.end());

    // Two uint8_t AO labels sum to 0..510. Keep at least the
    // panel interval implied by any one density element in a band.
    double threshold[511] = {};
    // Leave 10 bins of margin when trimming small D coefficients. Discounting
    // these terms too early distorts density derivatives in diffuse tails.
    constexpr int trim_margin = 10;
    // A zero scale disables coefficient trimming for strongly imbalanced densities.
    if (scale > 0.0) {
        for (int t = std::max(dbins, 0); t <= 510; ++t)
            threshold[t] = std::exp((dbins - trim_margin - 1 - t) / scale);
    }

    // Group consecutive Hilbert-ordered panels into spatial chunks of chunk_panels
    // panels and accumulate XC updates into a worker-local rectangular pocket
    // matrix before flushing to vs:
    // 1. Eliminates dense per-thread private_v copies (up to 556 MB on taxol UKS),
    //    their kernel zero-page faults, and dense nao^2 thread reduction.
    // 2. Exploits Hilbert spatial locality: 16 adjacent panels (1,024 points) share
    //    nearly the same active shells, so their union fits in private L2 cache
    //    (50-600 KB) and turns random global AO scatters into local pocket updates.
    // 3. Empirical chunk_panels tradeoff: 16 is the U-curve minimum on 8T AVX-512
    //    (8 doubled setup/flush overhead at +3.10%; 32 widened pockets and coarsened
    //    dynamic load balance at +1.67%). On small grids (nb < 64 * threads), scale
    //    chunk_panels down to keep at least ~4 chunks per thread for load balance.
    const int threads = omp_get_max_threads();
    const int chunk_panels = (nb >= 64 * threads) ? 16 : std::max(1, std::min(16, nb / std::max(1, 4 * threads)));
    const int n_chunks = (nb + chunk_panels - 1) / chunk_panels;
    // Lock at shell granularity (nbas) rather than global AO granularity (nao)
    // because pocket flushes write whole (sh_i, sh_j) lower-triangle shell blocks.
    vector<omp_lock_t> shell_locks(threads > 1 ? nbas : 0);
    for (auto &lock : shell_locks) omp_init_lock(&lock);
    zero_lower_v(ns, nbas, ao_loc, vpairs, vs);

#pragma omp parallel reduction(+:totals[:3])
    {
        vector<double> work, shell_scratch, transpose_buf;
        vector<double> pocket_buf[2];
        vector<int> ao_index(max_width), pocket_idx(max_width), perm(max_width), active_shells(nbas);
        vector<int> ao_to_pocket(nao, 0), pocket_end(nao, 0), pshell_id(nbas), pshell_off(nbas), act_pshell(nbas);
        vector<uint8_t> ao_bins(max_width), raw_bins(max_width), cs_bins(max_width), pbins(nbas);
        // Each worker consumes a complete panel before moving to the next.
        const int ao_size = nc == 5 ? mgga_ao_stride : nc * B;
        vector<double> panel_buf(size_t(max_width) * ao_size + 8);
        double *ao = align64(panel_buf.data());

#pragma omp for schedule(dynamic, 1)
        for (int chunk = 0; chunk < n_chunks; ++chunk) {
            const int p0 = chunk * chunk_panels;
            const int p1 = std::min(nb, p0 + chunk_panels);

            // Build the chunk's rectangular pocket layout (pocket_rows x pocket_cols).
            //
            // Across panels in [p0, p1), every panel AO satisfies cs_bin <= ao_bins <= pbins[sh].
            // In eval_panel_matrix, row r requires ao_bins[r] + max_bin >= vbins and column
            // j < bra_width requires 2 * ao_bins[j] >= vbins. Sorting chunk shells by descending
            // pbins therefore guarantees:
            //   - every scattered row lands in [0, pocket_rows)  (pbins[sh] + max_pbin >= vbins)
            //   - every scattered col lands in [0, pocket_cols)  (2 * pbins[sh] >= vbins)
            //
            // pshell_id is populated in ascending global shell order (sh = 0..nbas-1) while
            // pshell_off holds the descending-pbins pocket offset. Because pshell_id is strictly
            // increasing, the flush loop (idx_w < idx_u => sh_j < sh_i) writes exclusively into
            // the lower triangle of vs under shell_locks[sh_i].
            std::fill_n(pbins.data(), nbas, uint8_t(0));
            int max_pbin = 0;
            for (int p = p0; p < p1; ++p) {
                const uint8_t *sb = mask + size_t(p) * nbas;
                const int low = lowest[p];
                for (int sh = 0; sh < nbas; ++sh) {
                    const uint8_t b = sb[sh];
                    if (b >= low && b > pbins[sh]) {
                        pbins[sh] = b;
                        if (b > max_pbin) max_pbin = b;
                    }
                }
            }
            const int min_vbin = std::max(1, vbins - max_pbin);
            int bin_cnt[256] = {};
            for (int sh = 0; sh < nbas; ++sh) {
                const int b = pbins[sh];
                if (b >= min_vbin) bin_cnt[b] += ao_loc[sh + 1] - ao_loc[sh];
            }
            int pocket_rows = 0;
            int pocket_cols = 0;
            for (int b = 255; b >= min_vbin; --b) {
                const int c = bin_cnt[b];
                bin_cnt[b] = pocket_rows;
                pocket_rows += c;
                if (2 * b >= vbins) pocket_cols = pocket_rows;
            }
            int n_pshell = 0;
            if (pocket_cols > 0) {
                for (int sh = 0; sh < nbas; ++sh) {
                    const int b = pbins[sh];
                    if (b < min_vbin) continue;
                    const int poff = bin_cnt[b];
                    const int len = ao_loc[sh + 1] - ao_loc[sh];
                    bin_cnt[b] += len;
                    pshell_id[n_pshell] = sh;
                    pshell_off[n_pshell] = poff;
                    ++n_pshell;
                    const int g0 = ao_loc[sh];
                    for (int a = 0; a < len; ++a) {
                        ao_to_pocket[g0 + a] = poff + a;
                        pocket_end[poff + a] = poff + len;
                    }
                }
            }

            double *vp[2] = {nullptr, nullptr};
            int zeroed_rows[2] = {0, 0}, active_cols[2] = {0, 0};

            for (int panel = p0; panel < p1; ++panel) {
                eval_panel(panel, cart, nbas, atm, bas, env, ao_loc, coords,
                           mask, lowest.data(), active_shells.data(), ao_index.data(), ao_bins.data(),
                           ao, shell_scratch, nc);
                const int n = widths[panel];
                alignas(64) double den[10 * B] = {}, wv[10 * B] = {};

                // Pass 0: screened density; pass 1: unscreened retry if rho or tau < 0.
                for (int pass = 0; pass < 2; ++pass) {
                    int base_bins = dbins;
                    if (pass == 1) {
                        if (!has_negative_density(den, ns, nc))
                            break;
                        std::fill_n(den, ns * nc * B, 0.0);
                        base_bins = 0;
                    }
                    if (!n) continue;
                    const int group = (nc == 4) ? 1 : ns;
                    for (int spin = 0; spin < ns; spin += group) {
                        eval_panel_density(n, nc, group, nao, base_bins, pass == 0, threshold,
                                           ao_index.data(), ao_bins.data(), ao,
                                           dms.get() + spin * matrix_size,
                                           den + spin * nc * B, work);
                    }
                }

                alignas(64) double exc[B];
                const int len = std::min(B, size - panel * B);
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

                const int count = ns * nc * B;
                const size_t off = size_t(panel) * count;
                if (prev_wv) {
                    const double *pw = prev_wv + off;
                    double *nw = next_wv + off;
#pragma omp simd
                    for (int i = 0; i < count; ++i) {
                        const double cur = wv[i];
                        const double old = pw[i];
                        nw[i] = cur;
                        wv[i] = cur - old;
                    }
                } else {
                    std::copy_n(wv, count, next_wv + off);
                }

                if (!n || !pocket_cols) continue;
                if (ns == 2 && nc != 4 &&
                    eval_panel_matrix_uks(n, nc, pocket_rows, pocket_cols, bins, vbins, scale,
                                          ao_index.data(), ao_to_pocket.data(),
                                          pocket_end.data(), pocket_idx.data(),
                                          perm.data(), raw_bins.data(), cs_bins.data(),
                                          ao_bins.data(), ao, wv,
                                          vp, pocket_buf, zeroed_rows, active_cols,
                                          transpose_buf, work)) {
                    continue;
                }
                int prefix = 0, ldb = 0;
                double *bra = nullptr;
                for (int spin = 0; spin < ns; ++spin) {
                    eval_panel_matrix(n, nc, pocket_rows, pocket_cols, bins, vbins, scale,
                                      ao_index.data(), ao_to_pocket.data(),
                                      pocket_end.data(), pocket_idx.data(),
                                      perm.data(), raw_bins.data(), cs_bins.data(),
                                      ao_bins.data(), ao, wv + spin * nc * B,
                                      vp[spin], pocket_buf[spin], zeroed_rows[spin], active_cols[spin],
                                      prefix, ldb, bra, transpose_buf, work);
                }
            }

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
                const int zr = zeroed_rows[spin];
                const int ac = active_cols[spin];
                if (!ac) continue;
                double *vps = vp[spin];
                for (int p = 0; p < ac; ++p) {
                    double *rp = vps + size_t(p) * pocket_cols;
                    for (int q = 0; q < p; ++q) {
                        const double s = rp[q] + vps[size_t(q) * pocket_cols + p];
                        rp[q] = s;
                        vps[size_t(q) * pocket_cols + p] = s;
                    }
                }
                int n_act = 0;
                for (int u = 0; u < n_pshell; ++u)
                    if (pshell_off[u] < zr) act_pshell[n_act++] = u;
                double *vs_spin = vs + spin * matrix_size;
                for (int idx_u = 0; idx_u < n_act; ++idx_u) {
                    const int u = act_pshell[idx_u];
                    const int sh_i = pshell_id[u];
                    const int gi0 = ao_loc[sh_i];
                    const int ni = ao_loc[sh_i + 1] - gi0;
                    const int pi0 = pshell_off[u];
                    const bool u_in_cols = (pi0 < ac);
                    const uint8_t *vp_row = vpairs + size_t(sh_i) * nbas;
                    if (threads > 1) omp_set_lock(&shell_locks[sh_i]);
                    for (int idx_w = 0; idx_w < idx_u; ++idx_w) {
                        const int w = act_pshell[idx_w];
                        const int pj0 = pshell_off[w];
                        const bool w_in_cols = (pj0 < ac);
                        if (!u_in_cols && !w_in_cols) continue;
                        const int sh_j = pshell_id[w];
                        if (!vp_row[sh_j]) continue;
                        const int gj0 = ao_loc[sh_j];
                        const int nj = ao_loc[sh_j + 1] - gj0;
                        if (w_in_cols) {
                            // Both u_in_cols && w_in_cols (already summed in core square)
                            // and !u_in_cols && w_in_cols (only forward row exists) are contiguous!
                            for (int a = 0; a < ni; ++a) {
                                double *dst = vs_spin + size_t(gi0 + a) * nao + gj0;
                                const double *src = vps + size_t(pi0 + a) * pocket_cols + pj0;
#pragma omp simd
                                for (int b = 0; b < nj; ++b) dst[b] += src[b];
                            }
                        } else {
                            // u_in_cols && !w_in_cols: only transposed block (pj0+b, pi0+a) exists.
                            for (int b = 0; b < nj; ++b) {
                                const double *src = vps + size_t(pj0 + b) * pocket_cols + pi0;
                                for (int a = 0; a < ni; ++a)
                                    vs_spin[size_t(gi0 + a) * nao + (gj0 + b)] += src[a];
                            }
                        }
                    }
                    if (u_in_cols && vp_row[sh_i]) {
                        for (int a = 0; a < ni; ++a) {
                            double *dst = vs_spin + size_t(gi0 + a) * nao + gi0;
                            const double *src = vps + size_t(pi0 + a) * pocket_cols + pi0;
                            for (int b = 0; b <= a; ++b) dst[b] += src[b];
                        }
                    }
                    if (threads > 1) omp_unset_lock(&shell_locks[sh_i]);
                }
            }
        }
    }
    for (auto &lock : shell_locks) omp_destroy_lock(&lock);
    finish_v(ns, nbas, ao_loc, vpairs, vs, cache_v, prev_wv != nullptr);
}

} // namespace DFT_SIMD
