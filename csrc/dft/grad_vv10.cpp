#include "dispatch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <memory>
#include <omp.h>
#include <vector>

#ifdef __AVX512F__
#include "numint_avx512.h"
#else
#include "numint_avx2.h"
#endif

namespace DFT_SIMD {

namespace {

constexpr int B = DFT_PANEL_SIZE;
constexpr double kVV10Thresh = 1e-8;
constexpr double Pi43 = 4.0 * M_PI / 3.0;

// Leave large scratch arrays uninitialized for parallel first touch.
template <typename T>
struct RawBuf {
    std::unique_ptr<T[]> ptr;
    explicit RawBuf(size_t n) : ptr(new T[n]) {}
    T *data() { return ptr.get(); }
    const T *data() const { return ptr.get(); }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

constexpr int VLF = 2 * lanes;
#ifdef __AVX512F__
static inline void vf_store(float *p, Vecf v) { _mm512_storeu_ps(p, v); }
static inline Vecf vf_set1(float x) { return _mm512_set1_ps(x); }
static inline Vecf vf_fma(Vecf a, Vecf b, Vecf c) { return _mm512_fmadd_ps(a, b, c); }
static inline Vecf vf_fnma(Vecf a, Vecf b, Vecf c) { return _mm512_fnmadd_ps(a, b, c); }
static inline double vf_hsum_d(Vecf v) {
    Vec lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
    Vec hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
    return _mm512_reduce_add_pd(lo + hi);
}
static inline Vecf vf_sum_rows(const Vecf v[4]) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}
static inline void vf_add_row_sums(double *dst, const Vecf v[4]) {
    auto to4d = [](Vecf v) -> __m256d {
        Vec s8 = _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)),
                              _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)));
        return _mm256_add_pd(_mm512_castpd512_pd256(s8), _mm512_extractf64x4_pd(s8, 1));
    };
    __m256d t01 = _mm256_hadd_pd(to4d(v[0]), to4d(v[1]));
    __m256d t23 = _mm256_hadd_pd(to4d(v[2]), to4d(v[3]));
    __m256d sum = _mm256_add_pd(_mm256_permute2f128_pd(t01, t23, 0x20),
                                _mm256_permute2f128_pd(t01, t23, 0x31));
    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), sum));
}
#else
static inline void vf_store(float *p, Vecf v) { _mm256_storeu_ps(p, v); }
static inline Vecf vf_set1(float x) { return _mm256_set1_ps(x); }
static inline Vecf vf_fma(Vecf a, Vecf b, Vecf c) { return _mm256_fmadd_ps(a, b, c); }
static inline Vecf vf_fnma(Vecf a, Vecf b, Vecf c) { return _mm256_fnmadd_ps(a, b, c); }
static inline double vf_hsum_d(Vecf v) {
    Vec lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    Vec hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
    return hsum(lo + hi);
}
static inline Vecf vf_sum_rows(const Vecf v[1]) { return v[0]; }
static inline void vf_add_row_sums(double *dst, const Vecf v[1]) { *dst += vf_hsum_d(v[0]); }
#endif

static inline Vecf vf_rcp(Vecf a) {
#ifdef __AVX512F__
    const Vecf seed = _mm512_rcp14_ps(a);
#else
    const Vecf seed = _mm256_rcp_ps(a);
#endif
    return vf_fma(seed, vf_fnma(a, seed, vf_set1(1.f)), seed);
}

constexpr int pair_tile = 384;
constexpr int fit_block = 384;

// A vector of partners, with each field starting on a cache line on AVX-512.
struct alignas(64) Partners {
    float x[VLF], y[VLF], z[VLF], om[VLF], k[VLF], q[VLF], qo[VLF];
};

// Sort the points of one atom into blocks by splitting the feature with
// the largest variance. The two log coordinates capture changes in the
// local VV10 parameters even when points are spatially close.
void partition(int *order, int n, const double *key, int stride) {
    if (n <= fit_block) return;
    double spread = 0.;
    const double *axis = key;
    for (int d = 0; d < 5; ++d) {
        const double *v = key + d*stride;
        double sum = 0., sq = 0.;
        for (int i = 0; i < n; ++i) {
            double x = v[order[i]];
            sum += x;
            sq += x*x;
        }
        double variance = sq - sum*sum/n;
        if (variance > spread) {
            spread = variance;
            axis = v;
        }
    }
    int mid = (n + fit_block - 1) / (2*fit_block) * fit_block;
    std::nth_element(order, order + mid, order + n, [=](int i, int j) { return axis[i] < axis[j]; });
    partition(order, mid, key, stride);
    partition(order + mid, n - mid, key, stride);
}

struct ActiveGrid {
    std::vector<int> index;
    RawBuf<double> x, y, z, omega, kappa, charge, scale;

    explicit ActiveGrid(int n)
        : index(n), x(n), y(n), z(n), omega(n), kappa(n), charge(n), scale(n) {}

    // The dimensionless feature scales and fit thresholds are empirical.
    void features(int p, double *v, int stride) const {
        v[0] = .20 * x[p];
        v[stride] = .20 * y[p];
        v[2*stride] = .20 * z[p];
        v[3*stride] = .18 * std::log(omega[p]);
        v[4*stride] = .30 * std::log(kappa[p]);
    }

    void pack_atom(int first, const std::vector<int> &indices, const double *rho,
                   const double *coords, const double *weights, const double *center,
                   double cvv, double Kvv) {
        const int n = indices.size();
        std::vector<double> key(5*n);
        std::vector<int> order(n);
        for (int i = 0; i < n; ++i) {
            const int p = first + i, j = indices[i];
            const int panel = j / B, g = j % B;
            const double *r = rho + size_t(panel)*4*B + g;
            const double *xyz = coords + size_t(panel)*3*B + g;
            const double d = r[0], gx = r[B], gy = r[2*B], gz = r[3*B];
            const double g2 = (gx*gx + gy*gy + gz*gz) / (d*d);
            x[p] = xyz[0] - center[0];
            y[p] = xyz[B] - center[1];
            z[p] = xyz[2*B] - center[2];
            omega[p] = std::sqrt(cvv*g2*g2 + Pi43*d);
            kappa[p] = Kvv * std::cbrt(std::sqrt(d));
            charge[p] = d * weights[j];
            features(p, key.data()+i, n);
            order[i] = i;
        }
        partition(order.data(), n, key.data(), n);
        for (double *field : {x.data(), y.data(), z.data(), omega.data(), kappa.data(), charge.data()}) {
            for (int i = 0; i < n; ++i) key[i] = field[first + order[i]];
            std::copy_n(key.data(), n, field+first);
        }
        for (int i = 0; i < n; ++i) {
            index[first+i] = indices[order[i]];
            double k = kappa[first+i];
            scale[first+i] = k * std::sqrt(k);
        }
    }
};

// Select interpolation nodes by pivoted Cholesky of a proxy covariance
// (1 + 2 |v_i-v_j|^2 / 3)^-3. For identical density parameters the VV10
// kernel has the same inverse cubic dependence on squared distance.
// K(i,i) = 1/(2 kappa_i^3), so weight the residual by q_i^2/kappa_i^3.
struct Fit {
    int first, n, atom, start = 0;
    int coarse = 0;
    std::vector<int> pivot;
    std::unique_ptr<float[]> L;

    void build(const ActiveGrid &grid, double *scratch) {
        double v[5*fit_block], diag[fit_block], wt[fit_block];
        for (int i = 0; i < n; ++i) {
            int j = first+i;
            grid.features(j, v+i, fit_block);
            const double q = grid.charge[j], k = grid.kappa[j];
            wt[i] = q*q / (k*k*k);
            diag[i] = 1.;
        }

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
        const int count = pivot.size()*n;
        L.reset(new float[count]);
        std::copy_n(scratch, count, L.get());
    }

    // P = L inv(L[pivot,:]). Apply P^T to q/scale by back substitution.
    void charges(const ActiveGrid &grid, double *out) const {
        double w[fit_block];
        for (int i = 0; i < n; ++i) w[i] = grid.charge[first+i] / grid.scale[first+i];
        for (int r = int(pivot.size())-1; r >= 0; --r) {
            const float *row = L.get() + n*r;
            double dot = 0.;
#pragma omp simd reduction(+:dot)
            for (int i = 0; i < n; ++i) dot += row[i]*w[i];
            double c = dot / row[pivot[r]];
            w[pivot[r]] -= c;
            out[r] = c * grid.scale[first+pivot[r]];
        }
    }

    // Reconstruct the residual field K(q-r) at the pivots and interpolate
    // it back to all points. The two derivatives are normalized by kappa
    // and omega, respectively, before interpolation.
    void expand(const double *s, const double *fac, const double *cor, double *val) const {
        double tmp[fit_block] = {};
        for (int r = 0; r < int(pivot.size()); ++r) {
            const float *row = L.get() + n*r;
            const int p = pivot[r], j = first+p;
            const double scale = s[j] * (fac ? fac[j] : 1.);
            const double c = ((cor[start+r] - .5*val[j])*scale - tmp[p]) / row[p];
#pragma omp simd
            for (int i = 0; i < n; ++i) tmp[i] += c*row[i];
        }
        for (int i = 0; i < n; ++i)
            val[first+i] += tmp[i] / (s[first+i] * (fac ? fac[first+i] : 1.));
    }
};

// Accumulate the potential, its two derivatives and the force on both
// sides of the tile using one reciprocal of
// gi gj (gi + gj), where gi = kappa_i + omega_i |r_i-r_j|^2.
// Pad rows to four and columns to vector width, then widen tile sums to double.
template <bool DoForce>
static void vv10_pair_block_f32(
        int ni, int nj,
        const float * __restrict__ vxi, const float * __restrict__ vyi,
        const float * __restrict__ vzi, const float * __restrict__ W0i,
        const float * __restrict__ Ki, const float * __restrict__ rpwi_p,
        const float * __restrict__ rwi_p,
        const Partners * __restrict__ columns,
        double * __restrict__ Fi, double * __restrict__ Ui, double * __restrict__ Wi,
        double * __restrict__ Fj, double * __restrict__ Uj, double * __restrict__ Wj,
        double &fx_tot, double &fy_tot, double &fz_tot) {
    alignas(64) float fj_blk[pair_tile];
    alignas(64) float uj_blk[pair_tile];
    alignas(64) float wj_blk[pair_tile];
    for (int j = 0; j < nj; j += VLF) {
        vf_store(fj_blk + j, vf_set1(0.0f));
        vf_store(uj_blk + j, vf_set1(0.0f));
        vf_store(wj_blk + j, vf_set1(0.0f));
    }

    // AVX-512 shares 16 partners across four rows. AVX2 processes
    // one row at a time to keep the accumulators in registers.
    constexpr int rows = VLF == 16 ? 4 : 1;
    struct Row { float x, y, z, om, k, q, qo; };
    Vecf bfx{}, bfy{}, bfz{};
    for (int i = 0; i < ni; i += rows) {
        alignas(64) Row row[rows];
        Vecf fi[rows]{}, ui[rows]{}, wi[rows]{};
        for (int m = 0; m < rows; ++m) {
            const int h = i + m;
            row[m] = {vxi[h], vyi[h], vzi[h], W0i[h], Ki[h], rpwi_p[h], rwi_p[h]};
        }
        for (int j = 0; j < nj; j += VLF) {
            const auto &p = columns[j/VLF];
#ifdef __AVX512F__
            // Allow memory broadcasts of the row scalars.
            asm("" : "+m"(row));
#endif
            // Separate the three loops so GCC can overlap the four independent
            // reciprocal refinements before updating the shared partner sums.
            Vecf r2[rows], gi[rows], gj[rows], gg[rows], gt[rows], inv[rows];
#pragma GCC unroll 4
            for (int m = 0; m < rows; ++m) {
                const Vecf dx = loadv(p.x) - vf_set1(row[m].x);
                const Vecf dy = loadv(p.y) - vf_set1(row[m].y);
                const Vecf dz = loadv(p.z) - vf_set1(row[m].z);
                r2[m] = vf_fma(dz, dz, vf_fma(dy, dy, dx * dx));
            }
#pragma GCC unroll 4
            for (int m = 0; m < rows; ++m) {
                gi[m] = vf_fma(r2[m], vf_set1(row[m].om), vf_set1(row[m].k));
                gj[m] = vf_fma(r2[m], loadv(p.om), loadv(p.k));
                gg[m] = gi[m] * gj[m];
                gt[m] = gi[m] + gj[m];
                inv[m] = vf_rcp(gg[m] * gt[m]);
            }
            Vecf b[rows], tj[rows], wj = loadv(wj_blk + j);
#pragma GCC unroll 4
            for (int m = 0; m < rows; ++m) {
                const Vecf a = loadv(p.q) * inv[m];
                b[m] = vf_set1(row[m].q) * inv[m];
                const Vecf inv_gt = gg[m] * inv[m];
                const Vecf gt_inv = gt[m] * inv[m];
                const Vecf ti = a * vf_fma(gj[m], gt_inv, inv_gt);
                tj[m] = b[m] * vf_fma(gi[m], gt_inv, inv_gt);
                fi[m] += a;
                ui[m] += ti;
                wi[m] = vf_fma(ti, r2[m], wi[m]);
                wj = vf_fma(tj[m], r2[m], wj);
                if constexpr (DoForce) {
                    const Vecf fm = vf_fma(vf_set1(row[m].qo), ti, loadv(p.qo) * tj[m]);
                    bfx = vf_fma(fm, loadv(p.x) - vf_set1(row[m].x), bfx);
                    bfy = vf_fma(fm, loadv(p.y) - vf_set1(row[m].y), bfy);
                    bfz = vf_fma(fm, loadv(p.z) - vf_set1(row[m].z), bfz);
                }
            }
            vf_store(fj_blk + j, loadv(fj_blk + j) + vf_sum_rows(b));
            vf_store(uj_blk + j, loadv(uj_blk + j) + vf_sum_rows(tj));
            vf_store(wj_blk + j, wj);
        }
        vf_add_row_sums(Fi + i, fi);
        vf_add_row_sums(Ui + i, ui);
        vf_add_row_sums(Wi + i, wi);
        // Widen AVX2 forces per row and AVX-512 forces once per tile.
        if (DoForce && (rows == 1 || i + rows == ni)) {
            fx_tot += vf_hsum_d(bfx);
            fy_tot += vf_hsum_d(bfy);
            fz_tot += vf_hsum_d(bfz);
            bfx = bfy = bfz = vf_set1(0.f);
        }
    }

    for (int j = 0; j < nj; j += VLF) {
        store_wide<true>(Fj + j, loadv(fj_blk + j));
        store_wide<true>(Uj + j, loadv(uj_blk + j));
        store_wide<true>(Wj + j, loadv(wj_blk + j));
    }
}

struct Fields {
    std::vector<double> f, u, w;
    explicit Fields(int n) : f(n), u(n), w(n) {}
};

// For charge q and its fitted representation r on the selected rows,
//
//   q^T K q / 2 = r^T K (q - r/2) + (q-r)^T K (q-r) / 2.
//
// Drop only the residual-residual interaction in the fit. One rectangular
// sweep gives K r on the grid, K (q - r/2) on the rows and the equal and
// opposite grid-translation forces. No pair matrix is stored.
void pair_response(const ActiveGrid &grid, const std::vector<int> &begin,
                   const double *atoms, double *th_grad, Fields &total) {
    const int natm = begin.size() - 1;
    const int ngrid = begin.back();
    const int threads = omp_get_max_threads();
    std::vector<Fit> fits;
    std::vector<int> offset(natm+1);
    for (int a = 0; a < natm; ++a) {
        int n = begin[a+1] - begin[a];
        offset[a+1] = offset[a] + (n + VLF-1) / VLF * VLF;
        for (int j = begin[a]; j < begin[a+1]; j += fit_block)
            fits.push_back({j, std::min(fit_block, begin[a+1]-j), a});
    }
    if (fits.empty()) return;
#pragma omp parallel
    {
        RawBuf<double> scratch(fit_block*fit_block);
#pragma omp for schedule(dynamic)
        for (int i = 0; i < int(fits.size()); ++i) fits[i].build(grid, scratch.data());
    }

    // Retain the full fit and the local beta term for weak points. Only
    // screen columns in the rectangular sum, after selecting the pivots.
    const int nc = offset.back();
    RawBuf<Partners> columns(nc / VLF);
    std::vector<int> position(ngrid, -1), end(natm);
#pragma omp parallel for
    for (int a = 0; a < natm; ++a) {
        int c = offset[a];
        for (int j = begin[a]; j < begin[a+1]; ++j) {
            if (std::abs(grid.charge[j]) < 1.e-11 * grid.scale[j]) continue;
            position[j] = c;
            auto &p = columns[c / VLF];
            int l = c % VLF;
            p.x[l] = grid.x[j];
            p.y[l] = grid.y[j];
            p.z[l] = grid.z[j];
            p.om[l] = grid.omega[j];
            p.k[l] = grid.kappa[j];
            p.q[l] = grid.charge[j];
            p.qo[l] = grid.charge[j] * grid.omega[j];
            ++c;
        }
        end[a] = (c + VLF-1) / VLF * VLF;
        for (; c < end[a]; ++c) {
            auto &p = columns[c / VLF];
            int l = c % VLF;
            p.x[l] = p.y[l] = p.z[l] = p.q[l] = p.qo[l] = 0.f;
            p.om[l] = p.k[l] = 1.f;
        }
    }

    // Beyond six bohr the smoother interaction uses a shorter prefix
    // of each interpolation basis. Both passes use the same quadrature.
    std::vector<uint8_t> distant(natm*natm);
    bool has_far = false;
    for (int a = 0; a < natm; ++a) {
        for (int b = 0; b < natm; ++b) {
            const double dx = atoms[3*a] - atoms[3*b];
            const double dy = atoms[3*a+1] - atoms[3*b+1];
            const double dz = atoms[3*a+2] - atoms[3*b+2];
            bool far = dx*dx + dy*dy + dz*dz > 36.;
            distant[a*natm+b] = far;
            has_far |= far;
        }
    }

    RawBuf<double> tf(size_t(threads)*nc), tu(size_t(threads)*nc), tw(size_t(threads)*nc);
    Fields field(ngrid);
    for (int far = 0; far <= int(has_far); ++far) {
        struct Block { int atom, first, count; };
        std::vector<Block> work;
        int nr = 0, group = 0;
        for (int a = 0; a < natm; ++a) {
            const int first = nr;
            while (group < int(fits.size()) && fits[group].atom == a) {
                Fit &fit = fits[group++];
                if (far) fit.pivot.resize(fit.coarse);
                fit.start = nr;
                nr += fit.pivot.size();
            }
            nr = (nr + 3) / 4 * 4;
            for (int i = first; i < nr; i += 64)
                work.push_back({a, i, std::min(64, nr-i)});
        }

        std::vector<float> x(nr), y(nr), z(nr), omega(nr), kappa(nr, 1.f), q(nr), qo(nr);
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < int(fits.size()); ++i) {
            const Fit &fit = fits[i];
            double r[fit_block];
            fit.charges(grid, r);
            for (int l = 0; l < int(fit.pivot.size()); ++l) {
                const int j = fit.first + fit.pivot[l], h = fit.start + l;
                x[h] = grid.x[j];
                y[h] = grid.y[j];
                z[h] = grid.z[j];
                omega[h] = grid.omega[j];
                kappa[h] = grid.kappa[j];
                q[h] = r[l];
                qo[h] = r[l] * grid.omega[j];
                // The pivot threshold is above the column screening threshold.
                int c = position[j];
                auto &p = columns[c / VLF];
                p.q[c % VLF] = grid.charge[j] - .5*r[l];
                p.qo[c % VLF] = p.q[c % VLF] * grid.omega[j];
            }
        }

        Fields row(nr);
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double *grad = th_grad + tid*3*natm;
            double *f = tf.data() + tid*nc, *u = tu.data() + tid*nc, *w = tw.data() + tid*nc;
            std::fill_n(f, nc, 0.);
            std::fill_n(u, nc, 0.);
            std::fill_n(w, nc, 0.);
#pragma omp for schedule(dynamic)
            for (int block = 0; block < int(work.size()); ++block) {
                const auto [a, i, m] = work[block];
                for (int b = 0; b < natm; ++b) {
                    if (distant[a*natm+b] != far) continue;
                    double fx = 0., fy = 0., fz = 0.;
                    auto kernel = a == b ? vv10_pair_block_f32<false> : vv10_pair_block_f32<true>;
                    for (int j = offset[b]; j < end[b]; j += pair_tile) {
                        int n = std::min(pair_tile, end[b]-j);
                        kernel(m, n, x.data()+i, y.data()+i, z.data()+i, omega.data()+i,
                               kappa.data()+i, q.data()+i, qo.data()+i, columns.data()+j/VLF,
                               row.f.data()+i, row.u.data()+i, row.w.data()+i, f+j, u+j, w+j,
                               fx, fy, fz);
                    }
                    grad[3*a] -= 3*fx;
                    grad[3*a+1] -= 3*fy;
                    grad[3*a+2] -= 3*fz;
                    grad[3*b] += 3*fx;
                    grad[3*b+1] += 3*fy;
                    grad[3*b+2] += 3*fz;
                }
            }
#pragma omp for
            for (int j = 0; j < ngrid; ++j) {
                int c = position[j];
                if (c < 0) continue;
                double fj = 0., uj = 0., wj = 0.;
                for (int t = 0; t < omp_get_num_threads(); ++t) {
                    fj += tf[c+t*nc];
                    uj += tu[c+t*nc];
                    wj += tw[c+t*nc];
                }
                field.f[j] = fj;
                field.u[j] = uj;
                field.w[j] = wj;
            }
        }
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < int(fits.size()); ++i) {
            const Fit &fit = fits[i];
            fit.expand(grid.scale.data(), nullptr, row.f.data(), field.f.data());
            fit.expand(grid.scale.data(), grid.kappa.data(), row.u.data(), field.u.data());
            fit.expand(grid.scale.data(), grid.omega.data(), row.w.data(), field.w.data());
            for (int j = fit.first; j < fit.first+fit.n; ++j) {
                total.f[j] += field.f[j];
                total.u[j] += field.u[j];
                total.w[j] += field.w[j];
                field.f[j] = field.u[j] = field.w[j] = 0.;
            }
            if (!far && has_far) {
                for (int l : fit.pivot) {
                    int j = fit.first + l, c = position[j];
                    auto &p = columns[c / VLF];
                    p.q[c % VLF] = grid.charge[j];
                    p.qo[c % VLF] = grid.charge[j] * grid.omega[j];
                }
            }
        }
    }
}

} // namespace

// Convert the spin-summed GGA density to weighted derivatives in place.
// dweight is the weight derivative per electron. Pair forces from moving
// the grid points accumulate directly into the XC workers' gradients.
void vv10_grad_weights(int natm, int size, const double *atoms, const double *coords,
                       const double *weights, const int32_t *atm_idx, const double *nlc,
                       double *rho_wv, double *dweight, double *thread_grads) {
    const double bvv = nlc[0], cvv = nlc[1];
    const int n_panels = (size + B - 1) / B;
    const double Kvv = bvv * 1.5 * M_PI * std::pow(9.0 * M_PI, -1.0 / 6.0);
    const double Beta = std::pow(3.0 / (bvv * bvv), 0.75) / 32.0;

    double center[3] = {};
    for (int a = 0; a < natm; ++a)
        for (int d = 0; d < 3; ++d)
            center[d] += atoms[3*a+d];
    for (double &x : center) x /= natm;

    // Keep the original panel order within each atom before partitioning.
    std::vector<std::vector<int>> indices(natm);
    for (int panel = 0; panel < n_panels; ++panel) {
        const double *rho = rho_wv + size_t(panel)*4*B;
        int start = panel*B;
        for (int g = 0; g < std::min(B, size-start); ++g) {
            if (rho[g] < kVV10Thresh) continue;
            indices[atm_idx[start+g]].push_back(start+g);
        }
    }
    std::vector<int> begin(natm+1);
    for (int a = 0; a < natm; ++a) begin[a+1] = begin[a] + indices[a].size();
    ActiveGrid grid(begin.back());
#pragma omp parallel for schedule(dynamic)
    for (int a = 0; a < natm; ++a)
        grid.pack_atom(begin[a], indices[a], rho_wv, coords, weights, center, cvv, Kvv);

    Fields fields(begin.back());
    pair_response(grid, begin, atoms, thread_grads, fields);

    // Restore the panel layout. Below the density cutoff PySCF sets the
    // nonlocal energy to zero before subtracting the beta correction.
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < n_panels * B; ++idx) {
        double *r = rho_wv + size_t(idx / B)*4*B + idx % B;
        if (idx >= size || r[0] < kVV10Thresh) {
            if (idx < size) dweight[idx] = -Beta;
            r[0] = r[B] = r[2*B] = r[3*B] = 0.;
        }
    }

#pragma omp parallel for schedule(static)
    for (int p = 0; p < begin.back(); ++p) {
        const int idx = grid.index[p];
        const int panel = idx / B;
        const int lane = idx % B;
        double *rp = rho_wv + size_t(panel) * 4 * B;
        const double R = rp[lane];
        const double gx = rp[B + lane], gy = rp[2 * B + lane], gz = rp[3 * B + lane];
        const double G = gx * gx + gy * gy + gz * gz;
        const double w0v = grid.omega[p];
        const double kv = grid.kappa[p];
        const double g_over_r2 = G / (R * R);
        const double w0tmp = cvv * g_over_r2 * g_over_r2;
        const double dW0dR = (0.5 * Pi43 * R - 2.0 * w0tmp) / w0v;
        const double dW0dG = (cvv * G) / (R * R * R * w0v);
        const double dKdR = (1.0 / 6.0) * kv;

        const double Fp = -1.5 * fields.f[p];
        const double vrho = Beta + Fp + 1.5 * (fields.u[p] * dKdR + fields.w[p] * dW0dR);
        const double vsigma = 1.5 * fields.w[p] * dW0dG;
        const double wg = weights[idx];

        dweight[idx] = Beta + Fp;
        rp[lane] = wg * vrho;
        const double fq = 2.0 * wg * vsigma;
        rp[B + lane] = fq * gx;
        rp[2 * B + lane] = fq * gy;
        rp[3 * B + lane] = fq * gz;
    }
}

} // namespace DFT_SIMD
