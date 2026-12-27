#pragma once
#include <memory>

namespace jk {

struct MixedTable;
std::shared_ptr<MixedTable> mixed_table(int max_roots, double ratio);

// get_k factors out the overall exchange coefficient in Python. The sign
// of omega (inverse bohr) selects the normalized operator for one K build.
//
// omega   ratio            operator           Rys evaluation
// 0       0                full               ordinary table
// > 0     0                LR                 rescaled ordinary rule
// < 0     0                SR                 direct interval quadrature
// < 0     [0.2,7]          SR + ratio * LR    mixed table
//
// Equal factors reduce to full range. For other nonzero LR/SR ratios
// Python combines separate full and LR builds. Only mixed Rys needs table.
struct RangeSeparation {
    double omega;
    double ratio;
    MixedTable* table;
};

// Each K worker sets the operator before entering the generated kernels.
// table is borrowed from the shared_ptr held by jk_build_k for this call.
inline thread_local RangeSeparation rsh{};

// One primitive quartet with rho = p*q/(p+q) and x = rho*|P-Q|^2.
// With roots, return n nodes in u^2 and weights before the ERI prefactor.
// For pure SR Boys evaluation roots is null and weights holds F_0..F_(n-1).
void range_quadrature(int n, double x, double rho, double* roots, double* weights);

} // namespace jk
