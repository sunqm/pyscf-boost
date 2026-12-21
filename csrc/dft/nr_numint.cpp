#include <algorithm>
#include <cmath>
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

// Accumulation is triangular in local order, so a global AO pair can
// have contributions on either side of the diagonal. Apply the symmetric
// geometry mask once while collecting the two halves in place.
static void finish_v(int nbas, const int *ao_loc, const uint8_t *pairs, double *v) {
    const size_t nao = ao_loc[nbas];
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < nbas; ++i) {
        for (int j = 0; j <= i; ++j) {
            const bool keep = pairs[size_t(i) * nbas + j];
            for (int a = ao_loc[i]; a < ao_loc[i + 1]; ++a) {
                const int b_end = std::min(a, ao_loc[j + 1]);
                for (int b = ao_loc[j]; b < b_end; ++b) {
                    const double sym = keep ? v[a * nao + b] + v[b * nao + a] : 0.0;
                    v[a * nao + b] = v[b * nao + a] = sym;
                }
                if (!keep && i == j) v[a * nao + a] = 0.0;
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
static void weight_ket(int nc, int stride, const double *wv, const double *ket,
                       double *weighted, int width) {
    for (int i = 0; i < width * B; i += B) {
        if (nc == 1) {
#pragma omp simd
            for (int g = 0; g < B; ++g) weighted[i + g] = wv[g] * ket[i + g];
        } else if (nc == 5) {
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const int h = 4 * i + g;
                const int j = (i / B) * mgga_ao_stride + g;
                const double gx = ket[B + j];
                const double gy = ket[2 * B + j];
                const double gz = ket[3 * B + j];
                const double val = ket[j];
                const double wt = 0.5 * wv[4 * B + g];
                weighted[h] = wv[g] * val + wv[B + g] * gx + wv[2 * B + g] * gy + wv[3 * B + g] * gz;
                weighted[B + h] = wt * gx + wv[B + g] * val;
                weighted[2 * B + h] = wt * gy + wv[2 * B + g] * val;
                weighted[3 * B + h] = wt * gz + wv[3 * B + g] * val;
            }
        } else {
#pragma omp simd
            for (int g = 0; g < B; ++g) {
                const int h = i + g;
                const int t = h + i;
                weighted[t + B] = ket[h];
                weighted[t] = 0.5 * wv[g] * ket[h]
                            + wv[B + g] * ket[stride + h]
                            + wv[2 * B + g] * ket[2 * stride + h]
                            + wv[3 * B + g] * ket[3 * stride + h];
            }
        }
    }
}

// Contract the weighted XC derivatives with the AO panel for one spin channel
// and scatter the local lower triangle into v.
static void eval_panel_matrix(int n, int nc, int nao, int base_bins, double scale,
                              const int *ao_index, const uint8_t *ao_bins,
                              const double *ao, const double *wv, double *v,
                              bool shared, vector<omp_lock_t> &locks,
                              int &prefix, int &ldb, double *&bra,
                              vector<double> &transpose_buf, vector<double> &work) {
    constexpr int fields = 4 * B;
    const int stride = n * B;

    // The weighted XC kernel can be tiny even on dense AO panels.
    // Estimate its size after summing both symmetric contributions.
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
    if (mag == 0.0) return;

    int bins = base_bins;
    if (mag < 1.0) bins += int(-scale * std::log(mag));
    // The first bra_width AOs all pass the pair cutoff with each other.
    // Each later AO can pair only with a prefix of that block in the local
    // lower triangle.
    int bra_width = 0;
    while (bra_width < n && 2 * ao_bins[bra_width] >= bins) ++bra_width;
    if (!bra_width) return;
    // Later weights can disqualify entire trailing AO rows.
    while (ao_bins[n - 1] + ao_bins[0] < bins) --n;

    // Density and ket weighting need adjacent points. Only the matrix bra
    // needs adjacent AOs, so transpose after screening determines the eligible
    // bra rows. Within each tile bra is [field][point][mr]. A second spin can
    // reuse the unweighted fields if its prefix fits.
    const int depth = (nc == 1) ? B : (nc == 5 ? fields : 2 * B);
    if (bra_width > prefix) {
        prefix = bra_width;
        ldb = (bra_width + mr - 1) / mr * mr;
        const size_t len = size_t(ldb) * depth + 8;
        if (transpose_buf.size() < len) transpose_buf.resize(len);
        bra = align64(transpose_buf.data());
        if (nc == 5) {
            for (int j = 0; j < bra_width; j += mr) {
                transpose_ao(std::min(mr, bra_width - j), fields,
                             ao + j * mgga_ao_stride, bra + j * fields,
                             mr, mgga_ao_stride);
            }
        } else {
            for (int j = 0; j < bra_width; j += mr) {
                transpose_ao(std::min(mr, bra_width - j), B,
                             ao + j * B, bra + j * depth, mr);
            }
        }
    }

    // GGA reuses the weighted prefix on both sides of the symmetric product.
    // Keep those ket rows in tmp until consumed. LDA and meta-GGA weight only the
    // ket, so every band can reuse tmp from the beginning.
    const int cached_kets = (nc == 4) ? bra_width : 0;
    const int ldv = ldb;
    const size_t tile_size = size_t(cols) * ldv;
    const size_t work_size = tile_size + size_t(std::max(cols, padded_cols(cached_kets))) * depth + 16;
    if (work.size() < work_size) work.resize(work_size);
    double *block = align64(work.data());
    double *tmp = align64(block + tile_size);

    if (nc == 4) {
        weight_ket(nc, stride, wv, ao, tmp, bra_width);
        for (int j = 0; j < bra_width; j += mr) {
            transpose_ao(std::min(mr, bra_width - j), B, tmp + 2 * j * B,
                         bra + (2 * j + mr) * B, mr, 2 * B);
        }
    }

    int end = n;
    for (int i0 = 0, width; i0 < n; i0 += width) {
        const int end_ket = (i0 < cached_kets) ? cached_kets : n;
        width = std::min(cols, end_ket - i0);
        const int k = (i0 < bra_width) ? std::min(bra_width, i0 + width)
                                       : shrink_limit(ao_bins, bins, i0, bra_width);
        if (!k) break;

        double *weighted = tmp;
        if (i0 < cached_kets) {
            weighted += i0 * 2 * B;
        } else {
            weight_ket(nc, stride, wv, ao + i0 * (nc == 5 ? mgga_ao_stride : B), weighted, width);
        }
        // One padded ket tile, bounded by its first row.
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

        for (int i = i0; i < i0 + width; ++i) {
            double *row = v + size_t(ao_index[i]) * nao;
            end = shrink_limit(ao_bins, bins, i, end);
            const int stop = std::min(end, i + 1);
            if (!stop) break;
            if (shared) omp_set_lock(&locks[ao_index[i]]);
            scatter_row(row, ao_index, block + (i - i0) * ldv, stop, shared);
            if (shared) omp_unset_lock(&locks[ao_index[i]]);
        }
    }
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
// Outputs and optional history
//   totals[3]           Accumulate electron counts in slots 0..ns-1 and
//                       total semilocal XC energy in slot 2
//   vs[ns][nao][nao]    Zeroed output for the symmetric XC matrices
//   prev_wv, next_wv    [nb][ns][nc][B] weighted XC derivatives.
//                       With prev_wv, vs contains the matrix update only.
//                       next_wv receives the full current derivatives.
void integrate(
        int ns, int nc, int cart, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm, double *vs,
        int size, const double *coords, const double *weights, const uint8_t *mask,
        const double *overlap, const uint8_t *vpairs, int bins, double grid_cutoff,
        double cutoff, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, double *totals, const double *prev_wv, double *next_wv) {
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

    // Use private matrices when the estimated pair work justifies reduction.
    // Worker zero writes directly to the caller's output in either mode.
    const int threads = omp_get_max_threads();
    size_t pair_work = 0;
    for (int width : widths) pair_work += size_t(width) * width;
    const bool shared = threads > 1 && pair_work < 16 * threads * matrix_size;
    const int extra = shared ? 0 : threads - 1;
    vector<double> private_v(extra * spin_size);
    // Panel order varies, so shared writes lock the global AO row.
    vector<omp_lock_t> locks(shared ? nao : 0);
    for (auto &lock : locks) omp_init_lock(&lock);

#pragma omp parallel reduction(+:totals[:3])
    {
        vector<double> work, shell_scratch, transpose_buf;
        const int worker = omp_get_thread_num();
        double *v = shared || worker == 0 ? vs : private_v.data() + (worker - 1) * spin_size;
        vector<int> ao_index(max_width), active_shells(nbas);
        vector<uint8_t> ao_bins(max_width);
        // Each worker consumes a complete panel before moving to the next.
        const int ao_size = nc == 5 ? mgga_ao_stride : nc * B;
        vector<double> panel_buf(size_t(max_width) * ao_size + 8);
        double *ao = align64(panel_buf.data());

#pragma omp for schedule(dynamic, 4)
        for (int panel = 0; panel < nb; ++panel) {
            eval_panel(panel, cart, nbas, atm, bas, env, ao_loc, coords,
                       mask, lowest.data(), active_shells.data(), ao_index.data(), ao_bins.data(),
                       ao, shell_scratch, nc);
            const int n = widths[panel];
            alignas(64) double den[10 * B] = {}, wv[10 * B] = {};

            // Pass 0: screened density; pass 1: unscreened retry if rho or tau < 0.
            for (int pass = 0; pass < 2; ++pass) {
                int base_bins = dbins;
                if (pass == 1) {
                    // Pair screening can make rho or tau negative in the tail.
                    // Retry the whole panel for both spins without the local
                    // pair cutoff or coefficient trimming. The AO list and
                    // the shell mask already applied to dms stay unchanged.
                    if (!has_negative_density(den, ns, nc))
                        break;
                    std::fill_n(den, ns * nc * B, 0.0);
                    base_bins = 0;
                }
                if (!n) continue;
                // GGA (nc == 4) keeps D*phi for the whole panel because later
                // bands add reflected terms to earlier rows. Process one spin
                // at a time to reuse that buffer. LDA and meta-GGA reduce
                // each tile immediately, so both UKS spins share one tile.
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

            // Only the matrix contraction is linear in wv. Density, counts and
            // energy use the current screened D even when the matrix update uses
            // derivative differences. Python adds the previous matrix after finish_v.
            const int count = ns * nc * B;
            const size_t off = size_t(panel) * count;
            std::copy_n(wv, count, next_wv + off);
            if (prev_wv) {
#pragma omp simd
                for (int i = 0; i < count; ++i) wv[i] -= prev_wv[off + i];
            }

            if (!n) continue;
            int prefix = 0, ldb = 0;
            double *bra = nullptr;
            for (int spin = 0; spin < ns; ++spin) {
                eval_panel_matrix(n, nc, nao, vbins, scale, ao_index.data(), ao_bins.data(),
                                  ao, wv + spin * nc * B,
                                  v + spin * matrix_size,
                                  shared, locks, prefix, ldb, bra, transpose_buf, work);
            }
        }
    }
    for (auto &lock : locks) omp_destroy_lock(&lock);

    if (extra) {
#pragma omp parallel for schedule(static)
        for (size_t row = 0; row < size_t(ns) * nao; ++row) {
            double *dst = vs + row * nao;
            for (int t = 0; t < extra; ++t) {
                const double *src = private_v.data() + t * spin_size + row * nao;
#pragma omp simd
                for (int j = 0; j < nao; ++j) dst[j] += src[j];
            }
        }
    }
    for (int spin = 0; spin < ns; ++spin)
        finish_v(nbas, ao_loc, vpairs, vs + spin * matrix_size);
}

} // namespace DFT_SIMD
