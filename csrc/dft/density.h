#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#ifdef __AVX512F__
#include "numint_avx512.h"
#else
#include "numint_avx2.h"
#endif

namespace DFT_SIMD {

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

// Pair thresholds are indexed by the sum of two uint8_t AO labels.
constexpr int pair_bins_size = 2 * UINT8_MAX + 1;

// Density screening is shared by SCF and gradient panels for one integration call.
struct DensityScreen {
    std::unique_ptr<double[]> dm;
    std::vector<double> row_norm2;
    double threshold[pair_bins_size] = {};
    double dcut = 0., scale;
    int dbins, vbins;

    DensityScreen(int ns, int nbas, const int *bas, const int *ao_loc,
                  const double *input, const double *overlap, int bins,
                  double grid_cutoff, double cutoff, bool &imbalanced);
};

// Save radial factors during AO evaluation for the GGA and meta-GGA
// gradient contraction. Both offsets are indexed by active shell i in
// atom order. ao_offset[i] is the first AO row in the bin-sorted products.
// Only radial_offset[i] indexes values, in doubles and in shell order.
//
// For example, a spherical d shell with two contractions has ten AO rows
// starting at ao_offset[i]. At values + radial_offset[i] it has six rows
// of B grid points each. Primes denote derivatives with respect to r^2.
//
//   contraction 0    [ e ] [ 2e' ] [ 4e'' ]
//   contraction 1    [ e ] [ 2e' ] [ 4e'' ]
//
// For one primitive and one contraction, spherical s through g and
// Cartesian s and p save only e. Recover 2e' = -2*alpha*e and
// 4e'' = 4*alpha^2*e. LDA gradients need no saved radial rows.
struct ShellRadials {
    int *ao_offset, *radial_offset;
    double *values;
};

int eval_panel(int panel, bool cart, int nbas, const int *atm, const int *bas,
               const double *env, const int *ao_loc, const double *coords,
               const uint8_t *mask, const int *lowest, int *active_shells, int *ao_index,
               uint8_t *ao_bins, double *ao, float *ao32, std::vector<double> &scratch,
               int nc, ShellRadials *save = nullptr);

static inline void relative_coords(const double *points, const double *center, double *xyz) {
#pragma omp simd
    for (int g = 0; g < B; ++g) {
        const double x = points[g] - center[0];
        const double y = points[B + g] - center[1];
        const double z = points[2 * B + g] - center[2];
        xyz[g] = x;
        xyz[B + g] = y;
        xyz[2 * B + g] = z;
        xyz[3 * B + g] = x*x + y*y + z*z;
    }
}

// Accumulate only after the contraction so FP32 products are widened
// before addition and earlier FP64 contributions retain their precision.
template<bool add>
static inline void store_result(double *dst, Vec x) {
    if constexpr (add) x += simd::load(dst);
    simd::store(dst, x);
}

template<bool add>
static inline void store_result(double *dst, Vecf x) {
    simd::store_wide<add>(dst, x);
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
    using V = decltype(simd::load(a));
    constexpr int width = sizeof(V)/sizeof(T);
    V sum[nc][nr] = {};
#pragma GCC unroll 2
    for (int k = 0; k < depth; ++k) {
        V x[nr];
#pragma GCC unroll 4
        for (int j = 0; j < nr; ++j) x[j] = simd::load(a + size_t(k) * lda + vector_stride * j);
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
            store_result<add>(v + i * ldv + j * width, sum[i][j]);
    }
}

// Density contraction T[i,g] = sum_j D[i,j] * AO[j,g] for one spin and field.
// A panel holds B = 64 grid points g (the last may be partial) and n active
// AOs sorted by decreasing screening bin. A band packs consecutive output
// rows i of D together. Its depth k counts screened partner AOs j in [0,k).
// A tile computes six output columns (spin, i) with SIMD across points g.
// SCF GGA and direct gradient products pack 24 rows per spin in four tiles
// and reuse off-diagonal coefficients for the reflected product, swapping
// i and j. SCF LDA and meta-GGA pack one tile per band, six RKS rows or
// three rows per UKS spin.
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
        contract_tile<reflect, dm_rows, density_cols, reflect || add>(k, a + g, lda, d, ldd, out + g, m);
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

// Return the number of partners to contract in FP64 before coefficient
// trimming. Zero means the whole band qualifies for FP32. Callers that
// reuse D in both directions pass gga_nvars to select one precision per
// band. SCF LDA and meta-GGA can split at a multiple of density_cols partners.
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
template<int m = B, class T>
static void symmetric_product(int i0, int width, int k, int ld, int bins, const uint8_t *ao_bins,
                        const T *ao, const T *tile, double *tmp) {
    constexpr int stride = m == B ? B : (sizeof(T) == 4 ? float_stride : mgga_ao_stride);
    int depth = k;
    for (int i = 0; i < width; i += density_cols) {
        // Later tiles cannot extend beyond their strongest row.
        depth = shrink_limit(ao_bins, bins, i0 + i, depth);
        density_product<m>(depth, ao, tile + i * ld, ld, tmp + (i0 + i) * m);
    }
    const int left = std::min(i0, k);
    int last = i0 + width;
    for (int j = 0; j < left; j += density_cols) {
        // A preceding AO can meet only a prefix of this band.
        last = shrink_limit(ao_bins, bins, j, last);
        density_product<m, true>(last - i0, ao + i0 * stride, tile + j, ld, tmp + j * m);
    }
}

static void reduce_gga_density(int stride, int used, const double *ao, const double *tmp,
                               double *rho_out) {
    // Keep four field reductions in registers across all AOs.
    for (int g = 0; g < B; g += lanes * dm_rows) {
        Vec sum[4][dm_rows] = {};
        for (int i = 0; i < used; i += B) {
            for (int j = 0; j < dm_rows; ++j) {
                const int h = i + g + j * lanes;
                const Vec t = simd::load(tmp + h);
                for (int c = 0; c < 4; ++c) sum[c][j] += t * simd::load(ao + c * stride + h);
            }
        }
        for (int c = 0; c < 4; ++c) {
            for (int j = 0; j < dm_rows; ++j) {
                const Vec t = sum[c][j];
                simd::store(rho_out + c * B + g + j * lanes, (c == 0) ? t : t + t);
            }
        }
    }
}

} // namespace DFT_SIMD
