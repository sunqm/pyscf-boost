#pragma once

#include "jk_data.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace md {

// Shell slots in the libcint basis array. Python fills slot 7 with
// the coordinate offset for the translated J geometry.
enum { ANG_OF = 1, NPRIM_OF, NCTR_OF, PTR_EXP = 5, PTR_COEFF, PTR_BAS_COORD, BAS_SLOTS };

constexpr int hermite_count(int l) { return (l+1)*(l+2)*(l+3)/6; }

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

struct Geometry {
        double max_bound;
        std::unique_ptr<double[]> coefficients;
        std::vector<double> bounds;
        std::vector<int> product;
};

struct MDRow {
        int pair, loc;
        size_t coeff;
        double max_b, sum_d;
};

struct MDPair {
        double a, r[3], scale;
        // After calibration only the sort priority and bin indices are needed.
        union { double density; int priority; };
        union { double bound; int dbin; };
        int loc;
        uint16_t l, bin;
};

void cache_Et_dot_dm(MDPair *, double *, double *, double *, double *, MDRow *, int *,
                     int *, int, double *, int, const Geometry *, double *, double);
void jengine_dot_Et(double *, double *, MDRow *, int *, int *, int, double *, int, const double *);

} // namespace md
