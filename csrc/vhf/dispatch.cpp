// The common library resolves the ISA at import. Keep the Python entry
// points at baseline ISA so only the selected kernel needs its extensions.
#include "../common/cpu_isa.h"
#include "md.h"
#include "special_tables.h"

#if defined(__GNUC__) || defined(__clang__)
#define JK_EXPORT __attribute__((visibility("default")))
#else
#define JK_EXPORT
#endif

extern "C" {

JK_EXPORT md::JCache* jk_create_j_cache() {
    return new (std::nothrow) md::JCache;
}

JK_EXPORT void jk_destroy_j_cache(md::JCache* cache) {
    delete cache;
}

using BuildJ = int(double*, double*, int*, double*, double, int*, int, double*,
                   md::JCache*);
BuildJ md_build_j_avx2, md_build_j_avx512;

// One real symmetric Cartesian density per call. Accumulate into a zeroed
// shell triangle. Python handles the AO transformation and symmetrization.
JK_EXPORT int jk_build_j(double* vj, double* dm, int* ao_loc, double* c2s_norm,
                         double tol, int* bas, int nbas, double* env,
                         md::JCache* cache) {
    jk_tables::prepare_boys();
    const int isa = boost_get_isa();
    auto build = isa == 2 ? md_build_j_avx512 : md_build_j_avx2;
    return build(vj, dm, ao_loc, c2s_norm, tol, bas, nbas, env, cache);
}

JK_EXPORT jk::KCache* jk_create_k_cache(int natm, const int* atm, int nbas, const int* bas,
                                            const double* env, int cart) {
    // Model the cache available to one dense AO matrix. prepare_k_cache
    // switches to spatial ordering above this size. These are tuning
    // assumptions for the two builds, independent of actual cache size.
    const size_t l2_bytes = boost_get_isa() == 2 ? 1024u * 1024u : 256u * 1024u;
    return jk::prepare_k_cache(natm, atm, nbas, bas, env, cart != 0, l2_bytes);
}

JK_EXPORT void jk_destroy_k_cache(jk::KCache* opt) {
    delete opt;
}

// dm and vk are disjoint C-order [n_dm, nao, nao] arrays in PySCF order.
// The driver uses vk for the reordered density until the final reduction.
JK_EXPORT void jk_build_k(const jk::KCache* opt, const double* dm, double* vk,
                          int n_dm, int hermi, double tol, int use_statistical_screening,
                          double omega, double ratio) {
    auto build = boost_get_isa() == 2 ? jk_avx512::build_k : jk_avx2::build_k;
    // Hold the table for all workers even if another caller changes ratio.
    auto table = ratio != 0 ? jk::mixed_table(opt->max_roots, ratio) : nullptr;
    build(*opt, dm, vk, n_dm, hermi, tol, use_statistical_screening, {omega, ratio, table.get()});
}

JK_EXPORT void jk_build_grad_j(double* grad, const double* dm, double j_factor, const int* ao_loc,
                               int natm, const int* bas, int nbas, const double* env,
                               const double* pair_bounds, double tol) {
    jk_tables::prepare_boys();
    auto build = boost_get_isa() == 2 ? jk_avx512::build_grad_j : jk_avx2::build_grad_j;
    build(grad, dm, j_factor, ao_loc, natm, bas, nbas, env, pair_bounds, tol);
}

JK_EXPORT void jk_build_grad_k(double* grad, const double* dm, int nspin, double k_factor,
                               double omega, double ratio, const int* ao_loc, int natm,
                               const int* bas, int nbas, const double* env,
                               const double* pair_bounds, double tol) {
    auto build = boost_get_isa() == 2 ? jk_avx512::build_grad_k : jk_avx2::build_grad_k;
    build(grad, dm, nspin, k_factor, omega, ratio, ao_loc, natm, bas, nbas, env, pair_bounds, tol);
}

} // extern "C"
