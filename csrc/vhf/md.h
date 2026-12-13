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

constexpr int hermite_offset(int l, int x, int y, int z)
{
        return hermite_count(l) - hermite_count(l-x) + y*(2*(l-x)+3-y)/2 + z;
}

struct MDRow {
        int pair, loc;
};

struct MDPair {
        double a, r[3], scale;
        // After calibration only the sort priority and bin indices are needed.
        union { double density; int priority; };
        union { double bound; int dbin; };
        int loc;
        uint16_t l, bin;
};

void cache_Et_dot_dm(MDPair *, double *, double *, double *, MDRow *, int *,
                     int *, int, double *, int);
void jengine_dot_Et(double *, double *, MDRow *, int *, int *, int, double *, int);

} // namespace md
