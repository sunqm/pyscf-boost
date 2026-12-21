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

__attribute__((always_inline)) static inline BVec becke_step_vec(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(bfma(d, bfnma(d, bset1(p.quadratic), bset1(p.linear)),
                             bset1(p.constant)));
}

__attribute__((always_inline)) static inline BVec becke_step_vec_rev(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(bfms(d, bfma(d, bset1(p.quadratic), bset1(p.linear)),
                             bset1(p.constant)));
}

static inline BVec complement_product(BVec p, BVec f) {
    return bfnma(p, f, p);  // p * (1 - f)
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
