// Between the two GGA passes, evaluate the VV10 response on the
// retained grid. For q_i = weight_i * rho_i the energy before scaling is
// E = beta sum_i q_i - 3/4 sum_ij q_i q_j K_ij.
#include "dispatch.h"
#include "../common/simd.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <cstdint>
#include <omp.h>
#include <vector>

namespace DFT_SIMD {

namespace {

using simd::F32;
using simd::fmadd;
using simd::splat;
using simd::load;
using simd::store;

constexpr int B = DFT_PANEL_SIZE;
constexpr double kVV10Thresh = 1e-8;  // PySCF VV10 density cutoff in electrons/bohr^3.
constexpr double Pi43 = 4.0 * M_PI / 3.0;

// AVX-512 shares partner loads across four independent rows. AVX2
// processes one row at a time to keep the accumulators in registers.
constexpr int VLF = simd::lanes_f32;
constexpr int rows = VLF == 16 ? 4 : 1;

inline F32 sum_rows(const F32 v[rows]) {
    if constexpr (rows == 4) return (v[0] + v[1]) + (v[2] + v[3]);
    return v[0];
}

// The 384 partners and their three FP32 sums occupy 15 KiB. The shorter
// row block limits the length of the FP32 force sum and balances the
// triangular traversal across workers.
constexpr int pair_tile = 384;
constexpr int row_block = 64;

// Each field spans one SIMD vector. Precompute qo = q * omega for the
// separation derivative shared by all pairs involving this point.
struct alignas(F32) Points {
    float x[VLF], y[VLF], z[VLF], om[VLF], k[VLF], q[VLF], qo[VLF];
};

// For each source charge q_j at distance R_ij from point i, define
//   g_i = kappa_i + omega_i R_ij^2,   g_j = kappa_j + omega_j R_ij^2
//   K_ij = 1 / (g_i g_j (g_i + g_j)),   lambda_i = 1/g_i + 1/(g_i + g_j).
//
// Holding q_j, g_j and R_ij fixed gives -dK_ij/dg_i = K_ij lambda_i.
//   F_i                 = sum_j q_j K_ij
//   U_i = -dF_i/dkappa_i = sum_j q_j K_ij lambda_i
//   W_i = -dF_i/domega_i = sum_j q_j K_ij lambda_i R_ij^2
//
// The extra R_ij^2 in W_i comes from dg_i/domega_i. The Becke weight
// response needs F_i separately from the two density derivatives.
struct Fields {
    std::vector<double> f, u, w;
    explicit Fields(int n) : f(n), u(n), w(n) {}
};

template <bool DoForce>
static void pair_block(const Points *left, int first, int ni, Fields &fi_out,
                       const Points *right, int start, int nj, Fields &fj_out,
                       double *force) {
    alignas(64) float fj_blk[pair_tile];
    alignas(64) float uj_blk[pair_tile];
    alignas(64) float wj_blk[pair_tile];
    for (int j = 0; j < nj; j += VLF) {
        store(fj_blk + j, splat(0.0f));
        store(uj_blk + j, splat(0.0f));
        store(wj_blk + j, splat(0.0f));
    }

    F32 bfx{}, bfy{}, bfz{};
    for (int i = 0; i < ni; i += rows) {
        F32 fi[rows]{}, ui[rows]{}, wi[rows]{};
        const auto &row = left[(first+i)/VLF];
        const int h = i % VLF;
        for (int j = 0; j < nj; j += VLF) {
            const auto &p = right[(start+j)/VLF];
            // Separate the three loops so GCC can overlap the four independent
            // reciprocal refinements before updating the shared partner sums.
            F32 r2[rows], gi[rows], gj[rows], gg[rows], gt[rows], inv[rows];
#pragma GCC unroll 4
            for (int m = 0; m < rows; ++m) {
                const F32 dx = load(p.x) - splat(row.x[h+m]);
                const F32 dy = load(p.y) - splat(row.y[h+m]);
                const F32 dz = load(p.z) - splat(row.z[h+m]);
                r2[m] = fmadd(dz, dz, fmadd(dy, dy, dx * dx));
            }
#pragma GCC unroll 4
            for (int m = 0; m < rows; ++m) {
                gi[m] = fmadd(r2[m], splat(row.om[h+m]), splat(row.k[h+m]));
                gj[m] = fmadd(r2[m], load(p.om), load(p.k));
                gg[m] = gi[m] * gj[m];
                gt[m] = gi[m] + gj[m];
                inv[m] = simd::rcp_nr(gg[m] * gt[m]);
            }
            F32 b[rows], tj[rows], wj = load(wj_blk + j);
#pragma GCC unroll 4
            for (int m = 0; m < rows; ++m) {
                const F32 a = load(p.q) * inv[m];
                b[m] = splat(row.q[h+m]) * inv[m];
                // gg*K = 1/(gi+gj), gt*K = 1/(gi*gj). One reciprocal
                // supplies both factors in -dK/dgi = K (1/gi + 1/(gi+gj)).
                const F32 inv_gt = gg[m] * inv[m];
                const F32 gt_inv = gt[m] * inv[m];
                const F32 ti = a * fmadd(gj[m], gt_inv, inv_gt);
                tj[m] = b[m] * fmadd(gi[m], gt_inv, inv_gt);
                fi[m] += a;
                ui[m] += ti;
                wi[m] = fmadd(ti, r2[m], wi[m]);
                wj = fmadd(tj[m], r2[m], wj);
                if constexpr (DoForce) {
                    const F32 fm = fmadd(splat(row.qo[h+m]), ti, load(p.qo) * tj[m]);
                    bfx = fmadd(fm, load(p.x) - splat(row.x[h+m]), bfx);
                    bfy = fmadd(fm, load(p.y) - splat(row.y[h+m]), bfy);
                    bfz = fmadd(fm, load(p.z) - splat(row.z[h+m]), bfz);
                }
            }
            store(fj_blk + j, load(fj_blk + j) + sum_rows(b));
            store(uj_blk + j, load(uj_blk + j) + sum_rows(tj));
            store(wj_blk + j, wj);
        }
        for (int m = 0; m < rows; ++m) {
            fi_out.f[first+i+m] += simd::hsum_wide(fi[m]);
            fi_out.u[first+i+m] += simd::hsum_wide(ui[m]);
            fi_out.w[first+i+m] += simd::hsum_wide(wi[m]);
        }
        // Each AVX2 lane sums twice as many partners as an AVX-512 lane.
        // Widen per row on AVX2 to limit cancellation in the force sum.
        if (DoForce && (rows == 1 || i + rows == ni)) {
            force[0] += simd::hsum_wide(bfx);
            force[1] += simd::hsum_wide(bfy);
            force[2] += simd::hsum_wide(bfz);
            bfx = bfy = bfz = splat(0.f);
        }
    }

    // The diagonal block is a full square. Its row sums already include
    // both orientations and each self interaction exactly once.
    if (left == right && first == start) return;
    for (int j = 0; j < nj; j += VLF) {
        simd::store_wide<true>(fj_out.f.data() + start + j, load(fj_blk + j));
        simd::store_wide<true>(fj_out.u.data() + start + j, load(uj_blk + j));
        simd::store_wide<true>(fj_out.w.data() + start + j, load(wj_blk + j));
    }
}

// Return F, U and W on the full grid. pivot_fields selects the traversal
// and provides a second output when the two sides use different charges.
//
// With pivot_fields == nullptr, both sides use the same grid and charges q.
// Visit one triangle of tiles and accumulate both endpoints into the result.
//
// Otherwise, pair the selected pivot rows with all grid columns in the
// current distance range. Let r be the fitted charges, zero off the pivots.
// The rectangular sum gives two potentials and their corresponding U and W.
//   returned fields   full grid      K r
//   *pivot_fields     pivot rows     K (q - r/2) evaluated at the pivots
// Fit::expand uses both outputs to recover the residual at the pivots.
Fields pair_response(const Points *left, const std::vector<int> &begin,
                     const Points *right, const std::vector<int> &cols,
                     double *thread_grads, Fields *pivot_fields = nullptr,
                     const double *atoms = nullptr, bool far = false) {
    const int natm = begin.size() - 1;
    std::vector<Fields> fields;
    for (int t = 0; t < omp_get_max_threads(); ++t) fields.emplace_back(cols.back());
    struct Block { int atom, first; };
    std::vector<Block> work;
    for (int a = 0; a < natm; ++a)
        for (int i = begin[a]; i < begin[a+1]; i += row_block)
            work.push_back({a, i});

    // Several workers can update the same grid column, so each keeps
    // private sums. Each pivot row belongs to one worker and needs no reduction.
#pragma omp parallel for schedule(dynamic)
    for (int block = 0; block < int(work.size()); ++block) {
        const int tid = omp_get_thread_num();
        double *grad = thread_grads + tid*3*natm;
        const auto [a, i] = work[block];
        const int ni = std::min(row_block, begin[a+1] - i);
        Fields &row = pivot_fields ? *pivot_fields : fields[tid];
        for (int b = pivot_fields ? 0 : a; b < natm; ++b) {
            if (pivot_fields) {
                // For owners over six bohr apart, use fewer pivots.
                // This empirical rule approximates field smoothness
                // even when the tails of the two grids overlap.
                const double dx = atoms[3*a] - atoms[3*b];
                const double dy = atoms[3*a+1] - atoms[3*b+1];
                const double dz = atoms[3*a+2] - atoms[3*b+2];
                if ((dx*dx + dy*dy + dz*dz > 36.) != far) continue;
            }
            double force[3] = {};
            // Points on the same atom translate together, preserving their separation.
            auto kernel = a == b ? pair_block<false> : pair_block<true>;
            const int start = !pivot_fields && a == b ? i : cols[b];
            for (int j = start; j < cols[b+1]; ) {
                const int nj = !pivot_fields && i == j ? ni : std::min(pair_tile, cols[b+1] - j);
                kernel(left, i, ni, row, right, j, nj, fields[tid], force);
                j += nj;
            }
            // Each tile represents -3/2 times its charge products times K.
            // Differentiating R^2 gives opposite signs and a factor of two.
            for (int d = 0; d < 3; ++d) {
                grad[3*a+d] -= 3 * force[d];
                grad[3*b+d] += 3 * force[d];
            }
        }
    }
#pragma omp parallel for
    for (int i = 0; i < cols.back(); ++i) {
        for (int t = 1; t < int(fields.size()); ++t) {
            fields[0].f[i] += fields[t].f[i];
            fields[0].u[i] += fields[t].u[i];
            fields[0].w[i] += fields[t].w[i];
        }
    }
    return std::move(fields[0]);
}

// Experimental potential interpolation. The block size trades local
// factorization cost against the total number of selected rows.
constexpr int fit_block = 384;
using Features = std::array<double, 5>;

// Group one atom's grid points for local Cholesky interpolation. Nearby
// points can have very different omega and kappa, so the five-dimensional
// key combines x, y, z, log(omega) and log(kappa) after scaling. Grouping
// points with similar keys reduces the number of pivots needed per block.
//
// As in a k-d tree, split recursively along the feature with the largest
// variance. Split near the middle at a multiple of fit_block so the caller
// can take consecutive blocks of 384 indices from order, with only the
// last block potentially shorter.
void partition_fit_blocks(int *order, int n, const Features *key) {
    if (n <= fit_block) return;
    double spread = 0.;
    int axis = 0;
    for (int d = 0; d < 5; ++d) {
        double sum = 0., sq = 0.;
        for (int i = 0; i < n; ++i) {
            double x = key[order[i]][d];
            sum += x;
            sq += x*x;
        }
        double variance = sq - sum*sum/n;
        if (variance > spread) {
            spread = variance;
            axis = d;
        }
    }
    int mid = (n + fit_block - 1) / (2*fit_block) * fit_block;
    std::nth_element(order, order + mid, order + n,
                     [=](int i, int j) { return key[i][axis] < key[j][axis]; });
    partition_fit_blocks(order, mid, key);
    partition_fit_blocks(order + mid, n - mid, key);
}

// Select interpolation nodes by pivoted Cholesky of a proxy covariance
// (1 + 2 |v_i-v_j|^2 / 3)^-3. For identical density parameters the VV10
// kernel has the same inverse cubic dependence on squared distance.
// K(i,i) = 1/(2 kappa_i^3), so weight the residual by q_i^2/kappa_i^3.
struct Fit {
    // index maps block positions into the packed grid. pivot contains
    // block positions. start locates their rows in the current pair pass.
    const int *index;
    int n, atom, start = 0;
    int coarse = 0;
    std::vector<int> pivot;
    std::vector<float> L;

    void build(const Features *key, const double *q, const double *kappa, double *scratch) {
        double v[5*fit_block], diag[fit_block], wt[fit_block];
        for (int i = 0; i < n; ++i) {
            int j = index[i];
            for (int d = 0; d < 5; ++d) v[d*fit_block+i] = key[j][d];
            const double k = kappa[j];
            wt[i] = q[j]*q[j] / (k*k*k);
            diag[i] = 1.;
        }

        // These two cutoffs control the weighted proxy residual for
        // nearby and distant owners. Neither bounds the gradient error.
        for (int r = 0; r < n; ++r) {
            double peak = 0.;
#pragma omp simd reduction(max:peak)
            for (int i = 0; i < n; ++i) peak = std::max(peak, diag[i]*wt[i]);
            if (peak < 3.e-16) break;
            if (peak >= 4.e-14) ++coarse;
            int p = 0;
            for (int i = 0; i < n; ++i) {
                if (diag[i]*wt[i] == peak) {
                    p = i;
                    break;
                }
            }
            pivot.push_back(p);
            double *a = scratch + r*n;
#pragma omp simd
            for (int i = 0; i < n; ++i) {
                double sq = 1.;
                for (int d = 0; d < 5; ++d) {
                    double delta = v[d*fit_block+p] - v[d*fit_block+i];
                    sq += delta*delta;
                }
                double b = (1. + 2.*sq) / 3.;
                a[i] = 1. / (b*b*b);
            }
            int l = 0;
            for (; l+4 <= r; l += 4) {
                const double *b = scratch + l*n;
                const double c0 = b[p], c1 = b[n+p], c2 = b[2*n+p], c3 = b[3*n+p];
#pragma omp simd
                for (int i = 0; i < n; ++i)
                    a[i] -= (b[i]*c0 + b[n+i]*c1) + (b[2*n+i]*c2 + b[3*n+i]*c3);
            }
            for (; l < r; ++l) {
                const double *b = scratch + l*n;
                const double c = b[p];
#pragma omp simd
                for (int i = 0; i < n; ++i) a[i] -= b[i]*c;
            }
            double inv = 1. / std::sqrt(diag[p]);
#pragma omp simd
            for (int i = 0; i < n; ++i) {
                a[i] *= inv;
                diag[i] -= a[i]*a[i];
            }
            diag[p] = 0.;
        }
        // Keep the factorization in double until the pivots are fixed.
        L.assign(scratch, scratch + pivot.size()*n);
    }

    // P = L inv(L[pivot,:]). Apply P^T to q/scale by back substitution.
    // Scaling by kappa^(3/2) makes the scaled kernel diagonal constant.
    void charges(const double *q, const double *scale, double *out) const {
        double w[fit_block];
        for (int i = 0; i < n; ++i) w[i] = q[index[i]] / scale[index[i]];
        for (int r = int(pivot.size())-1; r >= 0; --r) {
            const float *row = L.data() + n*r;
            double dot = 0.;
#pragma omp simd reduction(+:dot)
            for (int i = 0; i < n; ++i) dot += row[i]*w[i];
            double c = dot / row[pivot[r]];
            w[pivot[r]] -= c;
            out[r] = c * scale[index[pivot[r]]];
        }
    }

    // At each pivot, cor uses the packed pivot index and val the grid index.
    // Subtract half the grid field to isolate the residual at that point.
    //   cor - 0.5 val = K(q - r/2) - 0.5 K r = K(q - r)
    // Here r denotes the fitted charges. Apply the same subtraction
    // to U and W, scaling them by kappa and omega before interpolation.
    void expand(const double *s, const double *fac, const double *cor, double *val) const {
        double tmp[fit_block] = {};
        for (int r = 0; r < int(pivot.size()); ++r) {
            const float *row = L.data() + n*r;
            const int p = pivot[r], j = index[p];
            const double scale = s[j] * (fac ? fac[j] : 1.);
            const double c = ((cor[start+r] - .5*val[j])*scale - tmp[p]) / row[p];
#pragma omp simd
            for (int i = 0; i < n; ++i) tmp[i] += c*row[i];
        }
        for (int i = 0; i < n; ++i)
            val[index[i]] += tmp[i] / (s[index[i]] * (fac ? fac[index[i]] : 1.));
    }
};

// For fitted charges r on pivot points, approximate q^T K q / 2 by
// r^T K (q - r/2). This drops (q-r)^T K (q-r)/2. Interpolate the residual
// field back to the original grid. The pivot selection is not differentiated.
Fields fitted_response(const std::vector<Points> &grid, const std::vector<int> &begin,
                       const std::vector<std::vector<int>> &indices, const double *atoms,
                       const double *coords, const double *center, const double *weights,
                       const double *rho, const std::vector<double> &omega,
                       const std::vector<double> &kappa, double *thread_grads) {
    const int natm = indices.size(), ngrid = begin.back();
    std::vector<int> order(ngrid);
    std::vector<Features> key(ngrid);
    std::vector<double> q(ngrid), scale(ngrid);
#pragma omp parallel for
    for (int a = 0; a < natm; ++a) {
        int i = begin[a];
        for (int j : indices[a]) {
            // Empirical scales balance distances in bohr against relative
            // changes in the two local kernel parameters.
            const double *x = coords + size_t(j/B)*3*B + j%B;
            key[i] = {.20*(x[0]-center[0]), .20*(x[B]-center[1]), .20*(x[2*B]-center[2]),
                      .18*std::log(omega[i]), .30*std::log(kappa[i])};
            q[i] = weights[j] * rho[size_t(j/B)*4*B + j%B];
            scale[i] = kappa[i] * std::sqrt(kappa[i]);
            order[i] = i;
            ++i;
        }
        if (!indices[a].empty())
            partition_fit_blocks(order.data()+begin[a], i-begin[a], key.data());
    }
    std::vector<Fit> fits;
    for (int a = 0; a < natm; ++a) {
        const int n = indices[a].size();
        for (int j = 0; j < n; j += fit_block)
            fits.push_back({order.data()+begin[a]+j, std::min(fit_block, n-j), a});
    }
#pragma omp parallel
    {
        std::vector<double> scratch(fit_block*fit_block);
#pragma omp for schedule(dynamic)
        for (auto &fit : fits)
            fit.build(key.data(), q.data(), kappa.data(), scratch.data());
    }

    Fields total(ngrid);
    for (bool far : {false, true}) {
        std::vector<int> offset(natm+1);
        int group = 0;
        for (int a = 0; a < natm; ++a) {
            int nr = offset[a];
            while (group < int(fits.size()) && fits[group].atom == a) {
                Fit &fit = fits[group++];
                if (far) fit.pivot.resize(fit.coarse);
                fit.start = nr;
                nr += fit.pivot.size();
            }
            offset[a+1] = (nr + VLF-1) / VLF * VLF;
        }
        std::vector<Points> pivots(offset.back()/VLF), columns = grid;
        for (auto &p : pivots) std::fill_n(p.k, VLF, 1.f);
#pragma omp parallel for schedule(dynamic)
        for (const auto &fit : fits) {
            double r[fit_block];
            fit.charges(q.data(), scale.data(), r);
            for (int l = 0; l < int(fit.pivot.size()); ++l) {
                const int i = fit.index[fit.pivot[l]], j = fit.start+l;
                auto &p = pivots[j/VLF];
                auto &c = columns[i/VLF];
                const int h = j%VLF, m = i%VLF;
                p.x[h] = c.x[m];
                p.y[h] = c.y[m];
                p.z[h] = c.z[m];
                p.om[h] = c.om[m];
                p.k[h] = c.k[m];
                p.q[h] = r[l];
                p.qo[h] = r[l]*omega[i];
                c.q[m] = q[i] - .5*r[l];
                c.qo[m] = c.q[m]*omega[i];
            }
        }
        Fields row(offset.back());
        Fields field = pair_response(pivots.data(), offset, columns.data(), begin,
                                     thread_grads, &row, atoms, far);
#pragma omp parallel for
        for (const auto &fit : fits) {
            fit.expand(scale.data(), nullptr, row.f.data(), field.f.data());
            fit.expand(scale.data(), kappa.data(), row.u.data(), field.u.data());
            fit.expand(scale.data(), omega.data(), row.w.data(), field.w.data());
            for (int l = 0; l < fit.n; ++l) {
                const int i = fit.index[l];
                total.f[i] += field.f[i];
                total.u[i] += field.u[i];
                total.w[i] += field.w[i];
            }
        }
    }
    return total;
}

} // namespace

// Convert the spin-summed GGA density to weighted derivatives in place.
// The Becke pass multiplies dweight by rho * weight to differentiate
// the log partition. Explicit grid motion goes directly to thread_grads.
void vv10_grad_weights(int natm, int size, const double *atoms, const double *coords,
                       const double *weights, const int32_t *atm_idx, const VV10GradParams *nlc,
                       double *rho_wv, double *dweight, double *thread_grads) {
    const double bvv = nlc->b, cvv = nlc->c;
    const int n_panels = (size + B - 1) / B;
    // VV10 uses kappa = Kvv * rho^(1/6) and a uniform-gas correction Beta.
    const double Kvv = bvv * 1.5 * M_PI * std::pow(9.0 * M_PI, -1.0 / 6.0);
    const double Beta = std::pow(3.0 / (bvv * bvv), 0.75) / 32.0;

    double center[3] = {};
    for (int a = 0; a < natm; ++a)
        for (int d = 0; d < 3; ++d)
            center[d] += atoms[3*a+d];
    for (double &x : center) x /= natm;

    // Group by the atom that moves the grid point. Retain the grid index
    // to scatter the derivatives back into the GGA contraction layout.
    std::vector<std::vector<int>> indices(natm);
    for (int j = 0; j < n_panels*B; ++j) {
        double *r = rho_wv + size_t(j/B)*4*B + j%B;
        if (j < size && r[0] >= kVV10Thresh) {
            if (atm_idx == nullptr) {
                // With grid_response=False, all pair distances stay constant,
                // just as for points that move together with the same atom.
                // Grouping all points under one owner makes a == b for every
                // pair in pair_response, so pair_block<false> skips distance
                // derivatives but keeps density derivatives. grad_xc.cpp still
                // accumulates AO derivatives on their actual atomic centers.
                indices[0].push_back(j);
            } else {
                indices[atm_idx[j]].push_back(j);
            }
        } else {
            // PySCF sets the point energy to zero below the density cutoff
            // before subtracting beta in the weight response.
            if (j < size) dweight[j] = -Beta;
            r[0] = r[B] = r[2*B] = r[3*B] = 0.;
        }
    }

    // Pad each atom independently so every tile has a single owner on
    // each side and both dimensions contain complete SIMD vectors.
    std::vector<int> begin(natm+1);
    for (int a = 0; a < natm; ++a) {
        const int n = indices[a].size();
        begin[a+1] = begin[a] + (n + VLF-1) / VLF * VLF;
    }
    const int ngrid = begin.back();
    std::vector<Points> grid(ngrid/VLF);
    std::vector<double> omega(ngrid), kappa(ngrid);
#pragma omp parallel for
    for (int a = 0; a < natm; ++a) {
        int i = begin[a];
        for (int j : indices[a]) {
            const double *r = rho_wv + size_t(j/B)*4*B + j%B;
            const double *xyz = coords + size_t(j/B)*3*B + j%B;
            const double rho = r[0], gx = r[B], gy = r[2*B], gz = r[3*B];
            const double h = (gx*gx + gy*gy + gz*gz) / (rho*rho);
            omega[i] = std::sqrt(cvv*h*h + Pi43*rho);
            kappa[i] = Kvv * std::cbrt(std::sqrt(rho));
            const double q = rho * weights[j];

            // Center in FP64 before rounding to preserve small separations
            // when the molecule is far from the coordinate origin.
            auto &p = grid[i/VLF];
            const int l = i % VLF;
            p.x[l] = xyz[0] - center[0];
            p.y[l] = xyz[B] - center[1];
            p.z[l] = xyz[2*B] - center[2];
            p.om[l] = omega[i];
            p.k[l] = kappa[i];
            p.q[l] = q;
            p.qo[l] = q * omega[i];
            ++i;
        }
        // Zero charges leave the sums unchanged. Positive kappa keeps
        // the denominator finite even for a pair of padding lanes.
        for (; i < begin[a+1]; ++i) grid[i/VLF].k[i%VLF] = 1.f;
    }

    const Fields fields = nlc->interpolate
        ? fitted_response(grid, begin, indices, atoms, coords, center, weights,
                          rho_wv, omega, kappa, thread_grads)
        : pair_response(grid.data(), begin, grid.data(), begin, thread_grads);

#pragma omp parallel for
    for (int a = 0; a < natm; ++a) {
        int i = begin[a];
        for (int j : indices[a]) {
            const double f = fields.f[i], u = fields.u[i], w = fields.w[i];
            double *r = rho_wv + size_t(j/B)*4*B + j%B;
            const double rho = r[0], gx = r[B], gy = r[2*B], gz = r[3*B];
            const double sigma = gx*gx + gy*gy + gz*gz;
            // Each derivative includes rho from q = weight * rho.
            const double dw_dsigma = cvv * sigma / (rho*rho*rho * omega[i]);
            const double dw_drho = .5 * Pi43 * rho / omega[i] - 2 * dw_dsigma * sigma / rho;
            const double dk_drho = kappa[i] / 6.;

            // Both endpoints contribute to dE/dq. The GGA contraction
            // needs dE/d(grad rho), with d sigma/d(grad rho) = 2 grad rho.
            dweight[j] = Beta - 1.5 * f;
            r[0] = weights[j] * (dweight[j] + 1.5 * (u*dk_drho + w*dw_drho));
            const double factor = 3 * weights[j] * w * dw_dsigma;
            r[B] = factor * gx;
            r[2*B] = factor * gy;
            r[3*B] = factor * gz;
            ++i;
        }
    }
}

} // namespace DFT_SIMD
