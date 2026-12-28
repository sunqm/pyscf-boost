#pragma once

#include "jk_data.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace md {

// Shell slots in the libcint basis array. Python fills slot 7 with
// the coordinate offset for the translated J geometry.
enum { ANG_OF = 1, NPRIM_OF, NCTR_OF, PTR_EXP = 5, PTR_COEFF, PTR_BAS_COORD, BAS_SLOTS };

// A gradient raises one center by one power. Both sides of the symmetric
// J contraction use the same padded order for sources and potentials.
constexpr int max_pair_order = 2*jk::kMaxL + 1;
constexpr int max_r_order = 2*max_pair_order;

constexpr int hermite_count(int l) { return (l+1)*(l+2)*(l+3)/6; }

// For low orders store E[Hermite component][Cartesian AO pair] for
// contiguous dot products. At higher orders keep three 1D tables to
// avoid the product of both Cartesian dimensions and the Hermite count.
constexpr int factorized_order = 4;

constexpr int e_size(int a, int b)
{
        return a+b >= factorized_order ? 3*(a+1)*(b+1)*(a+b+1)
             : hermite_count(a+b)*jk::ncart(a)*jk::ncart(b);
}

constexpr int hermite_offset(int l, int x, int y, int z)
{
        return hermite_count(l) - hermite_count(l-x) + y*(2*(l-x)+3-y)/2 + z;
}

// Retain uninitialized storage across builds. Each caller clears only
// the portion it accumulates into, including when reusing a larger array.
template<class T>
struct Buffer {
        std::unique_ptr<T[]> data;
        size_t capacity = 0;

        T *get(size_t n) {
                if (n > capacity) {
                        data.reset(new T[n]);
                        capacity = n;
                }
                return data.get();
        }
};

struct PairBounds {
        double max_bound;
        std::vector<double> bounds;
};

// Publish the immutable bounds after the first successful J build.
using JCache = std::shared_ptr<const PairBounds>;

// Start of shell row i (all j <= i). pair counts primitive pair records,
// loc counts doubles in rho and jvec.
struct MDRow {
        int pair;
        size_t loc;
        double max_b, sum_d;
};

struct MDPair {
        // a is the exponent sum during product matching and its reciprocal
        // in the Coulomb kernel. r is the product center in the shifted frame.
        double a, r[3], scale;
        // A pair acts as both source and target. density times another
        // pair's bound estimates the contribution to that target. After
        // calibration dbin is this source's bin and bin is the first
        // source bin required by this target. priority only affects order.
        union { double density; int priority; };
        union { double bound; int dbin; };
        size_t loc;  // Original rho/jvec offset, unchanged by sorting and pruning.
        uint16_t l, bin;
};

void Et_dot_dm(MDPair *, double *, double *, double *, double *, MDRow *, int *,
               int *, int, double *, int, const PairBounds *, double);
void jengine_dot_Et(double *, double *, MDRow *, int *, int *, int, double *, int);

void grad_projection(MDPair *pairs, double *rho, const double *jvec, const double *dm,
                     const MDRow *rows, const int *loc, const int *bas, int nbas,
                     const double *env, const double *q, double *grad, int natm, double j_factor);

} // namespace md

namespace jk {

using BuildGradJ = void(double* grad, const double* dm, double j_factor, const int* ao_loc,
                        int natm, const int* bas, int nbas, const double* env,
                        const double* pair_bounds, double tol);
using BuildGradK = void(double* grad, const double* dm, int nspin, double k_factor,
                        double omega, double ratio, const int* ao_loc, int natm,
                        const int* bas, int nbas, const double* env,
                        const double* pair_bounds, double tol);

} // namespace jk

namespace jk_avx2 {
jk::BuildGradJ build_grad_j;
jk::BuildGradK build_grad_k;
}
namespace jk_avx512 {
jk::BuildGradJ build_grad_j;
jk::BuildGradK build_grad_k;
}
