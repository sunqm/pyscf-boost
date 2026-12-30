#pragma once

// Shared Becke formulas using the vector operations of the selected ISA.
// The radius-adjusted distance is quadratic in the distance difference.
// Fold both scale factors into its coefficients once per atom pair.
struct PairParam { double linear, quadratic, constant; };
static constexpr double kSqrt0p5 = 0.70710678118654752440084436210484903928483593768847;

__attribute__((always_inline)) static inline BVec becke_switch(BVec u) {
    const BVec v1p5 = simd::splat(1.5);
    for (int t = 0; t < 3; ++t)
        u = u * simd::fnmadd(u, u, v1p5);
    return simd::max(simd::splat(0.), simd::fnmadd(simd::splat(kSqrt0p5), u, simd::splat(0.5)));
}

__attribute__((always_inline)) static inline BVec becke_pair_switch(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(simd::fmadd(
        d, simd::fnmadd(d, simd::splat(p.quadratic), simd::splat(p.linear)), simd::splat(p.constant)));
}

__attribute__((always_inline)) static inline BVec becke_pair_switch_rev(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(simd::fmsub(
        d, simd::fmadd(d, simd::splat(p.quadratic), simd::splat(p.linear)), simd::splat(p.constant)));
}

static inline BVec complement_product(BVec p, BVec f) {
    return simd::fnmadd(p, f, p);  // p * (1 - f)
}

// Compute partial Becke partition products among the selected nearby atoms.
// For each i in near_atoms, multiply f_ij over the other selected atoms j.
// Each unordered pair updates both products since f_ji = 1 - f_ij.
// Rows span two SIMD vectors of points. Rows outside near_atoms are untouched.
// If atoms remain, becke_near_products completes the selected rows against them.
__attribute__((always_inline)) static inline void becke_mutual_products(
        int natm, const PairParam *pairs, const double *distances, double *products,
        const int *near_atoms, int n_near) {
    constexpr int block_size = 2 * BLANES;
    const BVec vone = simd::splat(1.0);
    for (int a = 0; a < n_near; ++a) {
        double *product = products + size_t(near_atoms[a]) * block_size;
        simd::store(product, vone);
        simd::store(product + BLANES, vone);
    }
    for (int a = 1; a < n_near; ++a) {
        const int i = near_atoms[a];
        const PairParam *pair_row = pairs + size_t(i) * natm;
        const double *ri = distances + size_t(i) * block_size;
        double *pi = products + size_t(i) * block_size;
        BVec ri0 = simd::load(ri), ri1 = simd::load(ri + BLANES);
        BVec pi0 = simd::load(pi), pi1 = simd::load(pi + BLANES);
        for (int b = 0; b < a; ++b) {
            const int j = near_atoms[b];
            const double *rj = distances + size_t(j) * block_size;
            double *pj = products + size_t(j) * block_size;
            BVec f0 = becke_pair_switch(ri0, simd::load(rj), pair_row[j]);
            BVec f1 = becke_pair_switch(ri1, simd::load(rj + BLANES), pair_row[j]);
            pi0 *= f0;
            pi1 *= f1;
            simd::store(pj, complement_product(simd::load(pj), f0));
            simd::store(pj + BLANES, complement_product(simd::load(pj + BLANES), f1));
        }
        simd::store(pi, pi0);
        simd::store(pi + BLANES, pi1);
    }
}

// Choose one set of nearby atoms for the whole spatial panel. Their
// products and the denominator bound are still evaluated per point.
// becke_near_products processes six atoms in two passes of three on AVX-512
// or three passes of two on AVX2. Both loops assume this group size.
constexpr int becke_near = 6;
static void select_becke_atoms(int n, int n_pad, int m,
                               const double *bx, const double *by, const double *bz,
                               const double *atoms_x, const double *atoms_y, const double *atoms_z,
                               double *d2_vec, uint8_t *tag, int *S, int *rest,
                               double *prev_center, double &reuse, bool first) {
    constexpr int K = becke_near;
    const int kmid = m >> 1, klast = m - 1;
    const double third = 1.0 / 3.0;
    const double cx = (bx[0] + bx[kmid] + bx[klast]) * third;
    const double cy = (by[0] + by[kmid] + by[klast]) * third;
    const double cz = (bz[0] + bz[kmid] + bz[klast]) * third;

    // Only the candidate indices are reused. The grid builder sets first
    // at chunk boundaries for reproducible selection. Gradient workers
    // retain their own candidates across chunks and recompute every weight.
    double dx = cx - prev_center[0], dy = cy - prev_center[1], dz = cz - prev_center[2];
    if (!first && dx * dx + dy * dy + dz * dz <= reuse) return;
    prev_center[0] = cx;
    prev_center[1] = cy;
    prev_center[2] = cz;

    const BVec vcx = simd::splat(cx), vcy = simd::splat(cy), vcz = simd::splat(cz);
    for (int i = 0; i < n_pad; i += BLANES) {
        BVec dx = simd::load(atoms_x + i) - vcx;
        BVec dy = simd::load(atoms_y + i) - vcy;
        BVec dz = simd::load(atoms_z + i) - vcz;
        simd::store(d2_vec + i, simd::fmadd(dx, dx, simd::fmadd(dy, dy, dz * dz)));
    }

    double S_dist[K];
    for (int t = 0; t < K; ++t) { S[t] = -1; S_dist[t] = 1e300; }
    for (int i = 0; i < n; ++i) {
        double dr2 = d2_vec[i];
        if (dr2 < S_dist[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && dr2 < S_dist[pos - 1]) {
                S_dist[pos] = S_dist[pos - 1];
                S[pos] = S[pos - 1];
                --pos;
            }
            S_dist[pos] = dr2;
            S[pos] = i;
        }
    }

    // Squared distances make this a displacement of up to one quarter
    // of the sixth atom's distance. Reuse can change which products are
    // completed first, but the omission budget is recomputed per point.
    reuse = S_dist[K - 1] / 16;
    for (int t = 0; t < K; ++t) tag[S[t]] = 1;
    int n_rest = 0;
    for (int i = 0; i < n; ++i)
        if (!tag[i]) rest[n_rest++] = i;
    for (int t = 0; t < K; ++t) tag[S[t]] = 0;
}

namespace {
// Output and running bounds for one element's radial-angular product grid.
struct AtomicGrid {
    double *x, *y, *z, *vol;
    int out;
    BVec xmin = simd::splat(1e300), xmax = simd::splat(-1e300);
    BVec ymin = simd::splat(1e300), ymax = simd::splat(-1e300);
    BVec zmin = simd::splat(1e300), zmax = simd::splat(-1e300);

    void expand(int cnt, const double *rv_pad, const double *rw_pad,
                int n_a, const double *ang);
};
}
