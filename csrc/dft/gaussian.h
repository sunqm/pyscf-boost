#pragma once
#include "dispatch.h"
#include <vector>

namespace DFT_SIMD {

// One full panel. xyz holds x, y, z and squared distance from the shell
// center. The two output strides are in doubles. Scratch belongs to the worker.
// A zero field stride requests just the values for LDA.
void eval_ao(
        double *out, int ao_stride, int field_stride, bool cart, int l,
        const double *xyz, const double *alpha, const double *coeff,
        int nprim, int nctr, std::vector<double> &scratch);

} // namespace DFT_SIMD
