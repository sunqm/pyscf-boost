// AVX-512 (W=8) driver TU
#define JK_SIMD_WIDTH 8
#include "driver_impl.h"

namespace jk {
int run_build_k_avx512(const DirectJKOpt& opt, const double* dm, double* vk,
                       int n_dm, int nao, int hermi, double tol, int screening_mode,
                       int nthreads, int regime_override, JKStats* stats) {
    return jk_avx512::run_build_k_impl(opt, dm, vk, n_dm, nao, hermi, tol, screening_mode,
                                       nthreads, regime_override, stats);
}
} // namespace jk
