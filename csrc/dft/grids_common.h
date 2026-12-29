#pragma once

// Shared Becke formulas using the vector operations of the selected ISA.
// The radius-adjusted distance is quadratic in the distance difference.
// Fold both scale factors into its coefficients once per atom pair.
struct PairParam { double linear, quadratic, constant; };
static constexpr double kSqrt0p5 = 0.70710678118654752440084436210484903928483593768847;

__attribute__((always_inline)) static inline BVec becke_switch(BVec u) {
    const BVec v1p5 = bset1(1.5);
    for (int t = 0; t < 3; ++t)
        u = u * bfnma(u, u, v1p5);
    return bmax(bset1(0.), bfnma(bset1(kSqrt0p5), u, bset1(0.5)));
}

__attribute__((always_inline)) static inline BVec becke_pair_switch(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(bfma(d, bfnma(d, bset1(p.quadratic), bset1(p.linear)),
                             bset1(p.constant)));
}

__attribute__((always_inline)) static inline BVec becke_pair_switch_rev(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(bfms(d, bfma(d, bset1(p.quadratic), bset1(p.linear)),
                             bset1(p.constant)));
}

static inline BVec complement_product(BVec p, BVec f) {
    return bfnma(p, f, p);  // p * (1 - f)
}

// Initialize the selected atoms' products over two SIMD vectors of points.
// Each unordered pair contributes f to one product and 1-f to the other.
__attribute__((always_inline)) static inline void becke_mutual_products(
        int n, const PairParam *pairs, const double *r, double *p,
        const int *S, int n_near) {
    constexpr int B2 = 2 * BLANES;
    const BVec vone = bset1(1.0);
    for (int t = 0; t < n_near; ++t) {
        double *pt = p + size_t(S[t]) * B2;
        bstore(pt, vone);
        bstore(pt + BLANES, vone);
    }
    for (int t = 1; t < n_near; ++t) {
        const int st = S[t];
        const PairParam *row_st = pairs + size_t(st) * n;
        const double *rt_p = r + size_t(st) * B2;
        double *pt_p = p + size_t(st) * B2;
        BVec rt0 = bload(rt_p), rt1 = bload(rt_p + BLANES);
        BVec pt0 = bload(pt_p), pt1 = bload(pt_p + BLANES);
        for (int u = 0; u < t; ++u) {
            const int su = S[u];
            const double *ru_p = r + size_t(su) * B2;
            double *pu_p = p + size_t(su) * B2;
            BVec f0 = becke_pair_switch(rt0, bload(ru_p), row_st[su]);
            BVec f1 = becke_pair_switch(rt1, bload(ru_p + BLANES), row_st[su]);
            pt0 *= f0;
            pt1 *= f1;
            bstore(pu_p,          complement_product(bload(pu_p), f0));
            bstore(pu_p + BLANES, complement_product(bload(pu_p + BLANES), f1));
        }
        bstore(pt_p, pt0);
        bstore(pt_p + BLANES, pt1);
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

    const BVec vcx = bset1(cx), vcy = bset1(cy), vcz = bset1(cz);
    for (int i = 0; i < n_pad; i += BLANES) {
        BVec dx = bload(atoms_x + i) - vcx;
        BVec dy = bload(atoms_y + i) - vcy;
        BVec dz = bload(atoms_z + i) - vcz;
        bstore(d2_vec + i, bfma(dx, dx, bfma(dy, dy, dz * dz)));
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
    BVec xmin = bset1(1e300), xmax = bset1(-1e300);
    BVec ymin = bset1(1e300), ymax = bset1(-1e300);
    BVec zmin = bset1(1e300), zmax = bset1(-1e300);

    void expand(int cnt, const double *rv_pad, const double *rw_pad,
                int n_a, const double *ang);
};
}
