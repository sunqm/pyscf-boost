#pragma once
#include <memory>

namespace jk {

struct MixedTable;
std::shared_ptr<MixedTable> mixed_table(int max_roots, double ratio);

// Positive omega selects LR, negative selects SR + ratio * LR.
struct RangeSeparation {
    double omega;
    double ratio;
    MixedTable* table;
};

// Each K worker sets the operator before entering the generated kernels.
inline thread_local RangeSeparation rsh{};

// Evaluate one primitive lane. For SR Boys orders 0..n-1, roots is null.
void range_quadrature(int n, double x, double rho, double* roots, double* weights);

} // namespace jk
