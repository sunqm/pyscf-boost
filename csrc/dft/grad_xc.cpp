#include "density.h"
#include "gaussian.h"
#include "../common/utils.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>

#ifdef __AVX512F__
#include "grids_avx512.h"
#else
#include "grids_avx2.h"
#endif

namespace DFT_SIMD {
namespace {

using std::vector;

static bool any_negative(const double *field) {
    int negative = 0;
#pragma omp simd reduction(|:negative)
    for (int g = 0; g < B; ++g) negative |= field[g] < 0.;
    return negative;
}

// For AO values A and symmetric D, rho = A^T D A. Both factors give
// the same derivative, so grad rho = 2 (grad A)^T D A. Only tau needs
// D applied to each derivative, with tau = sum_k (d_k A)^T D (d_k A)/2.
// Meta-GGA stores derivatives by AO or projected orbital.
// orb and dm_orb hold A and D*A. For projected meta-GGA, both point to L^T A.
template<int nc>
static void reduce_density(int norb, const double *orb, int orb_stride,
                           const double *dm_orb, double *__restrict__ density) {
    constexpr bool meta = nc == mgga_nvars;
    std::fill_n(density, nc * B, 0.0);
    for (int i = 0; i < norb; ++i) {
        const double *v = orb + i * orb_stride;
        const double *u = dm_orb + i * (meta ? 4 * B : B);
#pragma omp simd
        for (int g = 0; g < B; ++g) {
            density[g] += v[g] * u[g];
            if constexpr (meta) {
                const double x = v[B + g];
                const double y = v[2 * B + g];
                const double z = v[3 * B + g];
                density[B + g] += 2 * x * u[g];
                density[2 * B + g] += 2 * y * u[g];
                density[3 * B + g] += 2 * z * u[g];
                density[4 * B + g] += 0.5 * (x * u[B + g] + y * u[2 * B + g] + z * u[3 * B + g]);
            }
        }
    }
}

// Return D*A in packed AO order, with m contiguous doubles per output AO.
// Unlike a scalar density, a center derivative needs the product on every
// AO separately. Use the SCF GGA packing rules for all three XC families
// so the diagonal block has full weight and off-diagonal bands contribute
// in both directions. The shared band has to use one precision throughout.
template<int m>
static void apply_density_matrix(int n, int nao, int bins, const DensityScreen &screen, int spin,
                                 const int *index, const uint8_t *labels,
                                 const AONorm *norms, double limit, bool retry,
                                 const double *ao, const float *ao32, double *tile, float *tile32,
                                 int rank, double *orb, double *out) {
    if (rank > 0) {
        // tile holds L^T restricted to active AOs. Keep orb = L^T A for
        // the meta-GGA density reduction and form L orb for center derivatives.
        // The second GGA product reuses tile and overwrites orb.
        const int ld = padded_d(n);
        for (int i = 0; i < rank; i += density_cols)
            density_product<m>(n, ao, tile + i * ld, ld, orb + i * m);
        for (int i = 0; i < n; i += density_cols)
            for (int g = 0; g < m; g += dm_rows * lanes)
                contract_tile<true, dm_rows, density_cols>(
                    rank, orb + g, m, tile + i, ld, out + i * m + g, m);
        return;
    }

    const double *dm = screen.dm.get() + size_t(spin) * nao * nao;
    const double *threshold = screen.threshold;
    if (retry) {
        static constexpr double no_trim[pair_bins_size] = {};
        threshold = no_trim;
        bins = 0;
        norms = nullptr;
    }
    int end = n;
    for (int i = 0; i < n; i += density_band) {
        const int width = std::min(n - i, density_band);
        const int before = shrink_limit(labels, bins, i, end);
        if (before == 0) {
            std::fill_n(out + i * m, (n - i) * m, 0.0);
            break;
        }
        int ld = std::min(before, i + width);
        if (ld < i) ld = padded_d(ld);
        auto apply = [&](auto *block, const auto *fields) {
            const int k = pack_density_band(i, width, ld, end, before, gga_nvars, 1,
                                            nao, bins, threshold, index, labels, dm, block);
            std::fill(block + width * ld, block + padded_d(width) * ld, 0);
            symmetric_product<m>(i, width, k, ld, bins, labels, fields, block, out);
        };
        double d = 0.0;
        if (norms)
            for (int j = i; j < i + width; ++j) d = std::max(d, screen.row_norm2[index[j]]);
        if (norms && split_depth(norms, i, width, ld, d, limit, gga_nvars) == 0)
            apply(tile32, ao32);
        else
            apply(tile, ao);
    }
}

static inline BVec bmask_div_gt(BVec num, BVec den, BVec cut) {
#ifdef __AVX512F__
    return _mm512_maskz_div_pd(_mm512_cmp_pd_mask(den, cut, _CMP_GT_OQ), num, den);
#else
    BVec m = _mm256_cmp_pd(den, cut, _CMP_GT_OQ);
    return _mm256_and_pd(m, _mm256_div_pd(num, _mm256_max_pd(den, cut)));
#endif
}

// Per-worker scratch for the Becke products and their derivatives.
struct BeckeResponse {
    int natm, n_pad;
    vector<double> work, d2_vec;
    vector<uint8_t> tag, need_owner, active_atm;
    vector<int> active_list, rest;
    int S[becke_near];
    double prev_center[3] = {}, reuse = 0.0;
    bool first = true;

    BeckeResponse(int n, int padded)
        : natm(n), n_pad(padded), work(size_t(3) * n * B + 8), d2_vec(padded),
          tag(n), need_owner(n), active_atm(n), active_list(n), rest(n) {}

    static void accumulate_radial_deriv1(
            int atom, const double *bx, const double *by, const double *bz,
            const double *atoms, const double *r, const double *wa, double *grad_a,
            double *gf_x, double *gf_y, double *gf_z) {
        const BVec ax = simd::splat(atoms[3 * atom]);
        const BVec ay = simd::splat(atoms[3 * atom + 1]);
        const BVec az = simd::splat(atoms[3 * atom + 2]);
        // wa is minus the radial derivative. The grid and atom move in
        // opposite directions relative to one another. Suppress the undefined
        // unit vector for coincident points (within 1e-14 Bohr).
        const BVec vcut = simd::splat(1e-14);
        BVec vg_x = simd::splat(0.0), vg_y = simd::splat(0.0), vg_z = simd::splat(0.0);
        for (int k = 0; k < B; k += BLANES) {
            BVec dx = ax - simd::load(bx + k);
            BVec dy = ay - simd::load(by + k);
            BVec dz = az - simd::load(bz + k);
            BVec w_inv = bmask_div_gt(simd::load(wa + k), simd::load(r + k), vcut);
            BVec fx = dx * w_inv, fy = dy * w_inv, fz = dz * w_inv;
            vg_x += fx; vg_y += fy; vg_z += fz;
            simd::store(gf_x + k, simd::load(gf_x + k) + fx);
            simd::store(gf_y + k, simd::load(gf_y + k) + fy);
            simd::store(gf_z + k, simd::load(gf_z + k) + fz);
        }
        grad_a[0] -= simd::hsum(vg_x);
        grad_a[1] -= simd::hsum(vg_y);
        grad_a[2] -= simd::hsum(vg_z);
    }

    void accumulate(int npoints, const double *points, const int32_t *own, const double *e_g,
                    const double *atoms, const double *atoms_soa, const PairParam *pairs,
                    double *grad_loc, double *gf_x, double *gf_y, double *gf_z);
};

// The point's weight already includes its owner's share P_o / sum_i P_i.
// Contract e_g = rho_g * exc_g * w_g with d log(P_o / sum_i P_i) directly.
// This avoids storing a derivative for every atom pair and point.
void BeckeResponse::accumulate(
        int npoints, const double *points, const int32_t *own, const double *e_g,
        const double *atoms, const double *atoms_soa, const PairParam *pairs,
        double *grad_loc, double *gf_x, double *gf_y, double *gf_z) {
    if (natm <= 1) return;
    double sum_e = 0.0;
    for (int g = 0; g < npoints; ++g) sum_e += std::abs(e_g[g]);
    // Skip the whole panel when its absolute point energies sum to at
    // most 1e-13 Hartree. The reverse pass screens individual atoms below.
    if (sum_e <= 1e-13) return;
    double *r_buf = align64(work.data());
    double *p_buf = r_buf + size_t(natm) * B;
    double *c_buf = p_buf + size_t(natm) * B;
    const double *bx = points, *by = points + B, *bz = points + 2 * B;
    const double *atoms_x = atoms_soa, *atoms_y = atoms_x + n_pad, *atoms_z = atoms_y + n_pad;

    // Both the partition and its derivative use the same distances.
    for (int i = 0; i < natm; ++i) {
        const BVec ax = simd::splat(atoms_x[i]);
        const BVec ay = simd::splat(atoms_y[i]);
        const BVec az = simd::splat(atoms_z[i]);
        double *ri = r_buf + size_t(i) * B;
        for (int k = 0; k < B; k += BLANES) {
            BVec dx = simd::load(bx + k) - ax;
            BVec dy = simd::load(by + k) - ay;
            BVec dz = simd::load(bz + k) - az;
            simd::store(ri + k, bsqrt_fast(simd::fmadd(dx, dx, simd::fmadd(dy, dy, dz * dz))));
        }
    }

    // Form the mutual products of up to six nearby atoms. If there are
    // other atoms, complete these six products to bound the denominator.
    const BVec vone = simd::splat(1.0);
    const BVec vzero = simd::splat(0.0);
    const int n_near = std::min(natm, becke_near);
    const int n_rest = natm - n_near;
    if (n_rest > 0) {
        select_becke_atoms(natm, n_pad, npoints, bx, by, bz, atoms_x, atoms_y, atoms_z,
                           d2_vec.data(), tag.data(), S, rest.data(), prev_center, reuse, first);
        first = false;
    } else {
        for (int t = 0; t < n_near; ++t) S[t] = t;
    }

    // The two short buffers fit in the space used later for adjoints.
    constexpr int block_size = 2 * BLANES;
    static_assert(2 * block_size <= B);
    double *r2_buf = c_buf, *p2_buf = c_buf + size_t(natm) * block_size;
    std::fill_n(p_buf, size_t(natm) * B, 0.0);
    for (int g0 = 0; g0 < npoints; g0 += block_size) {
        const int nvalid = std::min(block_size, npoints - g0);
        for (int i = 0; i < natm; ++i) {
            simd::store(r2_buf + size_t(i) * block_size, simd::load(r_buf + size_t(i) * B + g0));
            simd::store(r2_buf + size_t(i) * block_size + BLANES, simd::load(r_buf + size_t(i) * B + g0 + BLANES));
        }
        becke_mutual_products(natm, pairs, r2_buf, p2_buf, S, n_near);
        if (n_rest > 0) {
            BVec vsig0, vsig1;
            becke_near_products(natm, pairs, r2_buf, p2_buf, S, rest.data(), n_rest, vsig0, vsig1);

            // Each missing switch is in [0,1], so the partial product bounds
            // the final value from above. Keep owners for the numerator and
            // retain every atom as a partner in surviving products.
            for (int k = 0; k < nvalid; ++k) need_owner[own[g0 + k]] = 1;
            const BVec vtol0 = vsig0 * simd::splat(1e-18);
            const BVec vtol1 = vsig1 * simd::splat(1e-18);
            // Complete surviving products against all other remaining atoms.
            for (int a = 0; a < n_rest; ++a) {
                const int ia = rest[a];
                BVec pa0 = simd::load(p2_buf + size_t(ia) * block_size);
                BVec pa1 = simd::load(p2_buf + size_t(ia) * block_size + BLANES);
                if (!need_owner[ia] && !bvec2_any_gt(pa0, pa1, vtol0, vtol1)) continue;
                const PairParam *pa_row = pairs + size_t(ia) * natm;
                BVec ra0 = simd::load(r2_buf + size_t(ia) * block_size);
                BVec ra1 = simd::load(r2_buf + size_t(ia) * block_size + BLANES);
                for (int idx = 0; idx < n_rest; ++idx) {
                    const int ib = rest[idx];
                    if (ib == ia) continue;
                    pa0 *= becke_pair_switch(ra0, simd::load(r2_buf + size_t(ib) * block_size), pa_row[ib]);
                    pa1 *= becke_pair_switch(ra1, simd::load(r2_buf + size_t(ib) * block_size + BLANES), pa_row[ib]);
                }
                simd::store(p_buf + size_t(ia) * B + g0, pa0);
                simd::store(p_buf + size_t(ia) * B + g0 + BLANES, pa1);
            }
            for (int k = 0; k < nvalid; ++k) need_owner[own[g0 + k]] = 0;
        }
        for (int t = 0; t < n_near; ++t) {
            const int ia = S[t];
            simd::store(p_buf + size_t(ia) * B + g0, simd::load(p2_buf + size_t(ia) * block_size));
            simd::store(p_buf + size_t(ia) * B + g0 + BLANES, simd::load(p2_buf + size_t(ia) * block_size + BLANES));
        }
    }

    // With sigma = sum_i P_i, the coefficient of d log P_i is
    // c_i = e_g * (delta_{i,own[g]} - P_i / sigma). Omit the response
    // where sigma <= 1e-14 to avoid dividing by a vanishing partition.
    alignas(64) double sigma[B] = {};
    for (int i = 0; i < natm; ++i) {
        const double *pi = p_buf + size_t(i) * B;
        for (int k = 0; k < B; k += BLANES)
            simd::store(sigma + k, simd::load(sigma + k) + simd::load(pi + k));
    }
    alignas(64) double e_inv_sig[B] = {};
    for (int g = 0; g < npoints; ++g)
        if (sigma[g] > 1e-14) e_inv_sig[g] = e_g[g] / sigma[g];

    for (int i = 0; i < natm; ++i) {
        const double *pi = p_buf + size_t(i) * B;
        double *ci = c_buf + size_t(i) * B;
        for (int k = 0; k < B; k += BLANES)
            simd::store(ci + k, vzero - simd::load(e_inv_sig + k) * simd::load(pi + k));
    }
    // Subtract before scaling so nearly equal owner and total products
    // do not incur independent rounding from multiplication by e_g / sigma.
    for (int g = 0; g < npoints; ++g) {
        const int o = own[g];
        c_buf[size_t(o) * B + g] = e_inv_sig[g] * (sigma[g] - p_buf[size_t(o) * B + g]);
    }

    // Select the reverse-pass rows from all atoms, independently of the
    // six nearby atoms used to screen the forward products. Use sum_g |c_i(g)|
    // so opposite signs cannot cancel when deciding whether to skip the
    // entire row. Padded points have zero coefficients through e_inv_sig.
    // Both energy cutoffs (1e-13 and 1e-15 Hartree) are empirical. The
    // factor df/f can amplify small coefficients, so check the final gradient.
    int n_active = 0;
    for (int i = 0; i < natm; ++i) {
        const double *ci = c_buf + size_t(i) * B;
        double sum_c = 0.0;
#pragma omp simd reduction(+:sum_c)
        for (int g = 0; g < B; ++g) sum_c += std::abs(ci[g]);
        active_atm[i] = sum_c > 1e-15;
        if (active_atm[i]) active_list[n_active++] = i;
    }
    if (n_active == 0) return;

    // With f the switch for i and 1-f for j, each unordered pair gives
    // fij = d(f)/d(mu) * (c_i/f - c_j/(1-f)). For inactive j, drop only
    // the c_j term. Moving j still changes r_j and R_ij in the c_i term.
    // The 1e-14 switch cutoff excludes saturated endpoints from each division.
    //
    // Split d(mu) into d(r_i-r_j)/R and (r_i-r_j) d(1/R). Reuse the
    // product buffer for w = -dE/dr so each atom needs just one unit
    // vector per point. The second term shares (R_i-R_j)/R^3 across points.
    double *w_buf = p_buf;
    std::fill_n(w_buf, size_t(natm) * B, 0.0);
    const BVec v1p5 = simd::splat(1.5), v0p5 = simd::splat(0.5);
    const BVec vsqrt0p5 = simd::splat(kSqrt0p5);
    const BVec v13p5 = simd::splat(13.5);
    const BVec vcut14 = simd::splat(1e-14);

    // Visit each pair with at least one active atom once. Only pairs with
    // two active atoms can appear in both orders.
    for (int ai = 0; ai < n_active; ++ai) {
        const int i = active_list[ai];
        const double *ri = r_buf + size_t(i) * B;
        const double *ci = c_buf + size_t(i) * B;
        const PairParam *prow = pairs + size_t(i) * natm;
        double gi_x = 0.0, gi_y = 0.0, gi_z = 0.0;
        double *wi = w_buf + size_t(i) * B;

        for (int j = 0; j < natm; ++j) {
            if (j == i) continue;
            const bool act_j = active_atm[j] != 0;
            if (act_j && j < i) continue;
            const double *rj = r_buf + size_t(j) * B;
            const double *cj = c_buf + size_t(j) * B;
            double *wj = w_buf + size_t(j) * B;
            const PairParam &pp = prow[j];
            // PairParam stores linear = 1/(sqrt(2) R) and constant = a_ij/sqrt(2).
            const double inv_R = std::sqrt(2.0) * pp.linear;
            const double two_a_inv_R = 4.0 * pp.constant * pp.linear;
            const BVec vlin = simd::splat(pp.linear);
            const BVec vquad = simd::splat(pp.quadratic);
            const BVec vconst = simd::splat(pp.constant);
            const BVec vinv_R = simd::splat(inv_R), vtwo_a = simd::splat(two_a_inv_R);
            BVec vfdr = vzero;
#pragma GCC unroll 4
            for (int k = 0; k < B; k += BLANES) {
                const BVec dr = simd::load(ri + k) - simd::load(rj + k);
                BVec u = simd::fmadd(dr, simd::fnmadd(dr, vquad, vlin), vconst);
                // In the grid builder's scaled variable u, each cubic
                // u*(1.5-u^2) has derivative 3*(0.5-u^2). The input and
                // output each supply 1/sqrt(2), giving 3^3/2 = 13.5.
                // deriv is -df/dmu including the radius adjustment.
                BVec q = v13p5;
#pragma GCC unroll 3
                for (int t = 0; t < 3; ++t) {
                    q *= simd::fnmadd(u, u, v0p5);
                    u *= simd::fnmadd(u, u, v1p5);
                }
                const BVec deriv = q * simd::fnmadd(vtwo_a, dr, vone);
                BVec fij = bmask_div_gt(vzero - simd::load(ci + k) * deriv, simd::fnmadd(vsqrt0p5, u, v0p5), vcut14);
                if (act_j)
                    fij += bmask_div_gt(simd::load(cj + k) * deriv, simd::fmadd(vsqrt0p5, u, v0p5), vcut14);
                vfdr = simd::fmadd(fij, dr, vfdr);
                const BVec fr = fij * vinv_R;
                simd::store(wi + k, simd::load(wi + k) - fr);
                simd::store(wj + k, simd::load(wj + k) + fr);
            }
            const double scale = simd::hsum(vfdr) * (inv_R * inv_R * inv_R);
            const double dtx = scale * (atoms[3 * i] - atoms[3 * j]);
            const double dty = scale * (atoms[3 * i + 1] - atoms[3 * j + 1]);
            const double dtz = scale * (atoms[3 * i + 2] - atoms[3 * j + 2]);
            gi_x -= dtx; gi_y -= dty; gi_z -= dtz;
            grad_loc[3 * j] += dtx;
            grad_loc[3 * j + 1] += dty;
            grad_loc[3 * j + 2] += dtz;
        }
        grad_loc[3 * i + 0] += gi_x;
        grad_loc[3 * i + 1] += gi_y;
        grad_loc[3 * i + 2] += gi_z;
    }

    for (int a = 0; a < natm; ++a) {
        accumulate_radial_deriv1(a, bx, by, bz, atoms, r_buf + size_t(a) * B,
                                 w_buf + size_t(a) * B, grad_loc + 3 * a, gf_x, gf_y, gf_z);
    }
}

// LDA only needs the AO first derivatives already stored by eval_panel.
static void contract_lda_deriv1(
        int n, const int *ao_index, const int *ao_atom,
        const double *ao, const double *T, const double *wv,
        double *grad_loc, double *grid_fx, double *grid_fy, double *grid_fz) {
    const size_t stride = size_t(n) * B;
    for (int i = 0; i < n; ++i) {
        const int ia = ao_atom[ao_index[i]];
        const double *ti = T + size_t(i) * B;
        const double *dx = ao + stride + size_t(i) * B;
        const double *dy = ao + 2 * stride + size_t(i) * B;
        const double *dz = ao + 3 * stride + size_t(i) * B;
        double sx = 0.0, sy = 0.0, sz = 0.0;
#pragma omp simd reduction(+:sx, sy, sz)
        for (int g = 0; g < B; ++g) {
            const double wt = 2.0 * wv[g] * ti[g];
            const double fx = wt * dx[g];
            const double fy = wt * dy[g];
            const double fz = wt * dz[g];
            sx += fx; sy += fy; sz += fz;
            grid_fx[g] += fx; grid_fy[g] += fy; grid_fz[g] += fz;
        }
        grad_loc[3 * ia + 0] -= sx;
        grad_loc[3 * ia + 1] -= sy;
        grad_loc[3 * ia + 2] -= sz;
    }
}

// GGA and meta-GGA share the shell traversal. Only GGA needs H.
static void contract_gga_deriv1(
        bool meta, bool cart, int nshell, const int *active_shells,
        const int *atm, const int *bas, const double *env, const double *points,
        const ShellRadials &saved, const double *T, const double *H, const double *wv,
        double *grad_loc, double *grid_fx, double *grid_fy, double *grid_fz,
        vector<double> &shell_scratch) {
    alignas(64) double xyz[4 * B];
    const int t_fields = meta ? 4 * B : B;
    int last_atom = -1;
    double afx = 0.0, afy = 0.0, afz = 0.0;
    for (int i = 0; i < nshell; ++i) {
        const int sh = active_shells[i];
        const int *basis = bas + 8 * sh;
        const int atom = basis[0], l = basis[1];
        const int nprim = basis[2], nctr = basis[3];
        if (atom != last_atom) {
            if (last_atom >= 0) {
                grad_loc[3 * last_atom + 0] -= afx;
                grad_loc[3 * last_atom + 1] -= afy;
                grad_loc[3 * last_atom + 2] -= afz;
                afx = afy = afz = 0.0;
            }
            last_atom = atom;
            relative_coords(points, env + atm[6 * atom + 1], xyz);
        }
        const int ao_off = saved.ao_offset[i];
        contract_shell_deriv1(
            meta, cart, l, xyz, saved.values + saved.radial_offset[i], env[basis[5]],
            nprim, nctr, T + size_t(ao_off) * t_fields,
            meta ? nullptr : H + size_t(ao_off) * B, wv,
            afx, afy, afz, grid_fx, grid_fy, grid_fz, shell_scratch);
    }
    grad_loc[3 * last_atom + 0] -= afx;
    grad_loc[3 * last_atom + 1] -= afy;
    grad_loc[3 * last_atom + 2] -= afz;
}

} // namespace

// Fixed-D derivative of the semilocal or VV10 energy, in Hartree/Bohr.
// grad_out[atom][xyz] includes both AO factors, grid motion and the
// partition response. VV10 uses spin-summed GGA fields (ns=1, nc=4).
// coords[panel][xyz][point] has B lanes even in the last panel. Only
// the first size points have weights and owners in the compact grid order.
void grad_xc(
        int ns, int nc, int cart, int natm, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm,
        const int *ranks, const double *factors,
        int size, const double *coords, const double *weights, const int32_t *atm_idx,
        const uint8_t *mask, const double *overlap, int bins, double grid_cutoff,
        double cutoff, const double *atoms, const double *adjust, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, const int64_t *offsets, float *stats, double *grad_out,
        const VV10GradParams *nlc) {
    std::fill_n(grad_out, size_t(natm) * 3, 0.0);
    if (size <= 0) return;

    const int nb = (size + B - 1) / B;
    const int nao = ao_loc[nbas];
    const bool is_lda = nc == lda_nvars;

    vector<PairParam> pairs(size_t(natm) * natm);
    for (int i = 0; i < natm; ++i) {
        for (int j = 0; j < natm; ++j) {
            if (i == j) continue;
            const double dx = atoms[3 * i] - atoms[3 * j];
            const double dy = atoms[3 * i + 1] - atoms[3 * j + 1];
            const double dz = atoms[3 * i + 2] - atoms[3 * j + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv_R = 1.0 / std::sqrt(r2);
            const double aij = adjust[size_t(i) * natm + j];
            const double vd = kSqrt0p5 * inv_R;
            const double ai = kSqrt0p5 * aij;
            pairs[size_t(i) * natm + j] = {vd, 2.0 * ai * vd * vd, ai};
        }
    }
    const int n_pad = ((natm + BLANES - 1) / BLANES) * BLANES;
    vector<double> atoms_soa(size_t(3) * n_pad, 0.0);
    double *atoms_x = atoms_soa.data();
    double *atoms_y = atoms_x + n_pad;
    double *atoms_z = atoms_y + n_pad;
    for (int i = 0; i < natm; ++i) {
        atoms_x[i] = atoms[3 * i];
        atoms_y[i] = atoms[3 * i + 1];
        atoms_z[i] = atoms[3 * i + 2];
    }

    bool imbalanced;
    const DensityScreen screen(ns, nbas, bas, ao_loc, dm, overlap, bins, grid_cutoff, cutoff, imbalanced);
    // Unlike the SCF scalar reductions, each spin needs a full symmetric
    // product for the center derivatives. Its band width is independent of ns.
    const int fp32_min_n = is_lda ? 8 * lanes : 4 * lanes;
    // Empirical rounding allowances for T and the weighted GGA product H.
    // Dividing by FP32 unit roundoff 2^-24 converts each to a scale for
    // the norm test in split_depth. The T targets leave room for shell
    // screening in the 1e-9 Hartree/Bohr gradient tests (docs/grad/xc.md).
    const double tol_t = (nc == mgga_nvars) ? 1.2e-8 : 8e-9;
    const double tol_h = 1.6e-9;
    const double fp_scale_t = tol_t / 0x1p-24;
    const double fp_scale_h = tol_h / 0x1p-24;

    // screen_panels assigns floor(score)+1. Keep the entire bin containing
    // ao_cut. The empirical 1e4 multiplier drops weak shells early while
    // following the tighter dcut on weak fragments. Radial amplitudes do
    // not bound derivatives. A 2e-9 cap nearly exhausted the gradient
    // tolerance on penicillin V, hence the tighter 1e-9 cap.
    const double ao_cut = std::max(grid_cutoff, std::min(10000 * screen.dcut, 1e-9));
    const int floor_bin = 1 + int(bins * (1 - std::log(ao_cut) / std::log(grid_cutoff)));
    vector<int> widths(nb), lowest(nb);
    vector<int> ao_atom(is_lda ? nao : 0), shell_rsize(is_lda ? 0 : nbas);
    for (int sh = 0; sh < nbas; ++sh) {
        const int *b = bas + 8 * sh;
        if (is_lda)
            std::fill(ao_atom.begin() + ao_loc[sh], ao_atom.begin() + ao_loc[sh + 1], b[0]);
        else
            shell_rsize[sh] = shell_radial_size(cart, b[1], b[2], b[3]);
    }
    int max_rad = 0;
#pragma omp parallel for schedule(static) reduction(max:max_rad)
    for (int panel = 0; panel < nb; ++panel) {
        const uint8_t *shell_bins = mask + size_t(panel) * nbas;
        const int max_bin = *std::max_element(shell_bins, shell_bins + nbas);
        const int min_bin = std::max(floor_bin, screen.dbins - max_bin);
        int cnt = 0, rcnt = 0;
#pragma omp simd reduction(+:cnt, rcnt)
        for (int sh = 0; sh < nbas; ++sh) {
            if (shell_bins[sh] >= min_bin) {
                cnt += ao_loc[sh + 1] - ao_loc[sh];
                if (!is_lda) rcnt += shell_rsize[sh];
            }
        }
        lowest[panel] = min_bin;
        widths[panel] = cnt;
        max_rad = std::max(max_rad, rcnt);
    }
    const int max_width = *std::max_element(widths.begin(), widths.end());
    if (max_width == 0) return;
    const bool mixed = !imbalanced && max_width >= fp32_min_n;

    const int max_rank = *std::max_element(ranks, ranks + ns);
    const int nthreads = omp_get_max_threads();
    vector<double> thread_grads(size_t(nthreads) * natm * 3, 0.0);

    // VV10 needs the density on the full grid before the response pass.
    // The pair calculation replaces those four fields with weighted potentials.
    vector<double> rho_wv(nlc ? size_t(nb) * gga_nvars * B : 0);
    vector<double> nlc_dweight(nlc ? size : 0);
    auto run_panels = [&](bool collect_density) {
        const int tid = omp_get_thread_num();
        double *grad_loc = thread_grads.data() + size_t(tid) * natm * 3;

        vector<double> shell_scratch;
        vector<int> active_shells(nbas), ao_index(max_width);
        vector<int> shell_ao_off(is_lda ? 0 : nbas), shell_rad_off(is_lda ? 0 : nbas);
        vector<uint8_t> ao_bins(max_width);

        // Panel strides are multiples of a cache line. Align each allocation once.
        const size_t ao_size = size_t(max_width) * (nc == mgga_nvars ? mgga_ao_stride : 4 * B);
        vector<double> ao_buf(ao_size + max_rad + 8);
        double *ao = align64(ao_buf.data());
        double *rad = ao + ao_size;
        ShellRadials saved{shell_ao_off.data(), shell_rad_off.data(), rad};

        const int t_fields = (nc == mgga_nvars) ? 4 * B : B;
        const size_t t_size = size_t(padded_d(max_width)) * t_fields;
        const size_t orb_size = size_t(padded_d(max_rank)) * t_fields;
        const size_t h_size = nc == gga_nvars ? t_size : 0;
        vector<double> t_buf(ns * t_size + orb_size + h_size + 8);
        // Keep both spins' D*A through XC evaluation. The projection
        // intermediate and the weighted GGA product are used one spin at a time.
        double *products = align64(t_buf.data());
        double *orb = products + ns * t_size;
        double *H = orb + orb_size;
        // Only GGA needs the packed factors again after XC evaluation.
        const size_t tile_size = size_t(std::max(density_band, padded_d(max_rank))) * padded_d(max_width);
        const size_t tile_stride = nc == gga_nvars && max_rank > 0 ? tile_size : 0;
        vector<double> tile_buf(tile_size + (ns - 1) * tile_stride);

        const size_t ao32_size = size_t(max_width) * (nc == mgga_nvars ? float_stride : B);
        const size_t tile32_size = size_t(density_band) * padded_d(max_width);
        vector<float> narrow(mixed ? ao32_size + tile32_size + 16 : 0);
        float *ao32 = mixed ? align64(narrow.data()) : nullptr;
        float *tile32 = mixed ? ao32 + ao32_size : nullptr;

        BeckeResponse becke(natm, n_pad);

#pragma omp for schedule(dynamic, 16)
        for (int panel = 0; panel < nb; ++panel) {
            const int n = widths[panel];
            if (n == 0) continue;

            // For tagged densities Python supplies sqrt(occ) * C_occ^T
            // per spin. Rank zero selects the direct product.
            // Projection takes 2*n*rank multiply-adds per point and field.
            // The measured crossover allows for screening in the direct
            // product. Using 2*rank slowed vitamin C with WB97M-V.
            //
            // First matching condition                   Product for this panel
            // rank > 0 && n > 3*rank                     FP64 projection
            // imbalanced || n < fp32_min_n               direct FP64
            // otherwise                                  direct, FP32 if split_depth == 0
            //
            // The width cutoffs amortize conversion and norm setup. Even
            // on eligible panels the precision decision is per band.
            int rank[2] = {};
            bool direct = false;
            for (int s = 0; s < ns; ++s) {
                if (3 * ranks[s] < n) rank[s] = ranks[s];
                if (rank[s] == 0) direct = true;
            }
            const bool use_fp32_panel = direct && mixed && n >= fp32_min_n;
            const int nshell = eval_panel(
                panel, cart, nbas, atm, bas, env, ao_loc, coords, mask, lowest.data(),
                active_shells.data(), ao_index.data(), ao_bins.data(), ao,
                use_fp32_panel ? ao32 : nullptr, shell_scratch, nc, collect_density ? nullptr : &saved);

            const int npoints = std::min(B, size - panel * B);
            alignas(64) double density[10 * B], weights_xc[10 * B] = {}, exc[B];

            const AONorm *norms = nullptr;
            double limit_t = 0.0;
            if (use_fp32_panel) {
                auto record = reinterpret_cast<AONorm *>(stats) + offsets[panel];
                norms = panel_norms(record, n, ao, nc);
                double w2 = 0.0;
                for (int g = 0; g < npoints; ++g) {
                    const double wg = weights[size_t(panel) * B + g];
                    w2 += wg * wg;
                }
                const int nbands = (n + density_band - 1) / density_band;
                // Treat band errors as independent and scale their variance
                // by the squared quadrature weights. The floor on nb*w2
                // limits how far tiny weights can relax the norm test.
                limit_t = fp_scale_t * fp_scale_t / (std::max(1.0, double(nb) * w2) * nbands);
            }

            auto multiply = [&](int s, double *out, int bins, double limit, bool retry = false) {
                auto product = nc == mgga_nvars ? apply_density_matrix<4 * B>
                                                : apply_density_matrix<B>;
                product(n, nao, bins, screen, s, ao_index.data(), ao_bins.data(),
                        norms, limit, retry, ao, ao32,
                        tile_buf.data() + s * tile_stride, tile32, rank[s], orb, out);
            };

            for (int s = 0; s < ns; ++s) {
                double *T = products + s * t_size;
                double *den = density + s * nc * B;
                double *tile = tile_buf.data() + s * tile_stride;
                if (rank[s] > 0) {
                    // Beta follows all supplied alpha rows, even on panels
                    // where alpha uses the direct product.
                    const int offset = s == 0 ? 0 : ranks[0];
                    // Pack once, also for the second (weighted) GGA product.
                    const int ld = padded_d(n);
                    for (int i = 0; i < rank[s]; ++i) {
                        const double *row = factors + size_t(offset + i) * nao;
                        for (int j = 0; j < n; ++j)
                            tile[i * ld + j] = row[ao_index[j]];
                    }
                }

                // Screening or FP32 can make rho or tau negative in a tail.
                // Retry the direct T product once in FP64 without panel pair
                // cutoffs or coefficient trimming. The active shells and the
                // globally screened D stay fixed. Projection already uses FP64.
                for (int pass = 0; pass < 2; ++pass) {
                    const bool retry = pass > 0;
                    multiply(s, T, screen.dbins, limit_t, retry);
                    if (rank[s] > 0 && nc == mgga_nvars) {
                        // Projected rho and tau are sums of squares.
                        reduce_density<mgga_nvars>(rank[s], orb, 4 * B, orb, den);
                    } else if (nc == mgga_nvars) {
                        reduce_density<mgga_nvars>(n, ao, mgga_ao_stride, T, den);
                    } else if (nc == gga_nvars) {
                        reduce_gga_density(n * B, n * B, ao, T, den);
                    } else {
                        reduce_density<lda_nvars>(n, ao, B, T, den);
                    }
                    if (retry || rank[s] > 0) break;
                    if (!any_negative(den) && (nc != mgga_nvars || !any_negative(den + 4 * B))) break;
                }
            }

            if (collect_density) {
                std::copy_n(density, gga_nvars * B, rho_wv.data() + size_t(panel) * gga_nvars * B);
                continue;
            }

            if (nlc) {
                // The weight derivative includes the response of both VV10 points.
                std::copy_n(nlc_dweight.data() + size_t(panel) * B, npoints, exc);
                std::copy_n(rho_wv.data() + size_t(panel) * gga_nvars * B, gga_nvars * B, weights_xc);
            } else {
                // Evaluate both spins together so the mixed gradient invariant
                // contributes to each spin's Cartesian derivative weights.
                eval_weights(local_xc, lda, gga, mgga, nfn, xc, nvar, fac, ns, nc, npoints,
                             density, weights + size_t(panel) * B, exc, weights_xc);
            }

            // Contract the XC potential with AO derivatives for nuclear and
            // grid-point motion. LDA uses the stored AO gradients. GGA and
            // meta-GGA also need AO Hessians, contracted shell by shell.
            //
            // Each AO depends on point minus center, so the two derivatives
            // have opposite signs. Accumulate center derivatives in grad_loc.
            // Add the Becke response before scattering point derivatives to
            // the atoms that own the points.
            const double *pts = coords + size_t(panel) * 3 * B;
            alignas(64) double grid_fx[B] = {}, grid_fy[B] = {}, grid_fz[B] = {};
            for (int s = 0; s < ns; ++s) {
                const double *T = products + s * t_size;
                const double *wv = weights_xc + s * nc * B;
                if (nc == gga_nvars) {
                    // Prepare GGA product.
                    // GGA needs H = D (q . grad AO), where q is the weighted
                    // XC derivative with respect to grad rho. Combine the three
                    // directions first so only one density product is needed.
                    // Reuse the AO value slots now that both spin densities
                    // are complete. Keep AO derivatives for the other spin.
                    const int stride = n * B;
                    double max_q = 0.0;
#pragma omp simd reduction(max:max_q)
                    for (int g = 0; g < B; ++g) {
                        const double q = std::abs(wv[B + g]) + std::abs(wv[2 * B + g]) + std::abs(wv[3 * B + g]);
                        max_q = std::max(max_q, q);
                    }
                    if (max_q == 0.0) {
                        std::fill_n(H, stride, 0.0);
                    } else {
                        for (int i = 0; i < n; ++i) {
                            double *v = ao + i * B;
#pragma omp simd
                            for (int g = 0; g < B; ++g) {
                                v[g] = wv[B + g] * v[stride + g] + wv[2 * B + g] * v[2 * stride + g]
                                     + wv[3 * B + g] * v[3 * stride + g];
                                if (norms && rank[s] == 0) ao32[i * B + g] = float(v[g]);
                            }
                        }
                        // max_q bounds the L1 norm of the weighted gradient
                        // q. Thus |q.grad AO| <= max_q * max_k |d_k AO|.
                        // Include both AO factors. For q_scale < 1 the
                        // log-bin shift drops weaker pairs. The FP32 test
                        // uses q_scale squared since q already includes w_g.
                        const double q_scale = 2.0 * max_q;
                        const int h_shift = q_scale < 1.0 ? int(-screen.scale * std::log(q_scale)) : 0;
                        const int nbands = (n + density_band - 1) / density_band;
                        const double limit_h = fp_scale_h * fp_scale_h / (nb * q_scale * q_scale * nbands);
                        multiply(s, H, screen.dbins + h_shift, limit_h);
                    }
                    contract_gga_deriv1(false, cart != 0, nshell, active_shells.data(),
                                        atm, bas, env, pts, saved, T, H, wv, grad_loc,
                                        grid_fx, grid_fy, grid_fz, shell_scratch);
                } else if (is_lda) {
                    contract_lda_deriv1(n, ao_index.data(), ao_atom.data(), ao, T, wv,
                                        grad_loc, grid_fx, grid_fy, grid_fz);
                } else {
                    contract_gga_deriv1(true, cart != 0, nshell, active_shells.data(),
                                        atm, bas, env, pts, saved, T, nullptr, wv, grad_loc,
                                        grid_fx, grid_fy, grid_fz, shell_scratch);
                }
            }

            // handle grid_response=False
            if (atm_idx == nullptr) continue;

            const int32_t *own = atm_idx + size_t(panel) * B;
            // Adjoint Becke grid weight response.
            alignas(64) double e_g[B];
            const double *wp = weights + size_t(panel) * B;
            // exc is per electron. Differentiate the partition once per point.
            for (int g = 0; g < npoints; ++g) {
                const double rho = ns == 1 ? density[g] : density[g] + density[nc * B + g];
                e_g[g] = rho * exc[g] * wp[g];
            }
            becke.accumulate(npoints, pts, own, e_g, atoms, atoms_soa.data(), pairs.data(),
                             grad_loc, grid_fx, grid_fy, grid_fz);
            for (int g = 0; g < npoints; ++g) {
                const int o = own[g];
                grad_loc[3 * o + 0] += grid_fx[g];
                grad_loc[3 * o + 1] += grid_fy[g];
                grad_loc[3 * o + 2] += grid_fz[g];
            }
        }
    };

    if (nlc) {
#pragma omp parallel
        { run_panels(true); }
        vv10_grad_weights(natm, size, atoms, coords, weights, atm_idx, nlc,
                          rho_wv.data(), nlc_dweight.data(), thread_grads.data());
    }
#pragma omp parallel
    { run_panels(false); }

    for (int t = 0; t < nthreads; ++t) {
        const double *g = thread_grads.data() + size_t(t) * natm * 3;
        for (int i = 0; i < natm * 3; ++i) grad_out[i] += g[i];
    }
}

} // namespace DFT_SIMD
