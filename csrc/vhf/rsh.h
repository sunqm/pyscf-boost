#pragma once

namespace jk {

// Positive omega selects LR, negative selects SR + ratio * LR.
struct RangeSeparation {
    double omega;
    double ratio;
};

// Each K worker sets the operator before entering the generated kernels.
inline thread_local RangeSeparation rsh{};

// Evaluate one primitive lane. With roots == nullptr return Boys orders 0..n-1.
void range_quadrature(int n, double x, double rho, double* roots, double* weights);

} // namespace jk
