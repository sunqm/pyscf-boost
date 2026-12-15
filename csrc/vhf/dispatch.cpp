// Baseline x86-64 CPUID dispatcher & C ABI entry points.
// Compiled WITHOUT -mavx2 or -mavx512f so module load never SIGILLs on any x86-64 host.
#include "../common/cpu_isa.h"
#include "jk_data.h"

#if defined(__GNUC__) || defined(__clang__)
#define JK_EXPORT __attribute__((visibility("default")))
#else
#define JK_EXPORT
#endif

extern "C" {

using BuildJ = int(double*, double*, int*, double*, double, int*, int, double*, int,
                   jk::DirectJKOpt*);
BuildJ md_build_j_avx2, md_build_j_avx512;

JK_EXPORT int jk_build_j(double* vj, double* dm, int* ao_loc, double* c2s_norm,
                         double tol, int* bas, int nbas, double* env, int nthreads,
                         jk::DirectJKOpt* opt) {
    const int isa = boost_get_isa();
    auto build = isa == 2 ? md_build_j_avx512 : md_build_j_avx2;
    return build(vj, dm, ao_loc, c2s_norm, tol, bas, nbas, env, nthreads, opt);
}

JK_EXPORT void* jk_create_vhfopt(int natm, const int* atm, int nbas, const int* bas,
                                 int nenv, const double* env, int cart,
                                 size_t l2_bytes_override, int enable_sp_fusion,
                                 int enable_spatial_sort) {
    const int isa = boost_get_isa();
    size_t l2_bytes = l2_bytes_override;
    if (l2_bytes == 0) {
        l2_bytes = (isa == 2) ? (1024u * 1024u) : (256u * 1024u);
    }
    return jk::prepare_vhfopt(natm, atm, nbas, bas, nenv, env, cart != 0,
                              l2_bytes, enable_sp_fusion != 0, enable_spatial_sort != 0);
}

JK_EXPORT void jk_destroy_vhfopt(void* opt) {
    jk::destroy_vhfopt(static_cast<jk::DirectJKOpt*>(opt));
}

JK_EXPORT void jk_inspect_vhfopt(void* opt_ptr, int* out_nshells, int* out_ngroups,
                                 int* out_nao, int* out_has_gen_ctr, int* out_has_high_l,
                                 double* out_m_contrib, double* out_max_bound) {
    auto* opt = static_cast<jk::DirectJKOpt*>(opt_ptr);
    if (!opt) return;
    if (out_nshells) *out_nshells = opt->nshells;
    if (out_ngroups) *out_ngroups = opt->n_groups;
    if (out_nao) *out_nao = opt->nao;
    if (out_has_gen_ctr) *out_has_gen_ctr = opt->has_gen_ctr ? 1 : 0;
    if (out_has_high_l) *out_has_high_l = opt->has_high_l ? 1 : 0;
    if (out_m_contrib) *out_m_contrib = opt->M_contrib;
    if (out_max_bound) *out_max_bound = opt->q_global_max;
}

JK_EXPORT int jk_build_k(void* opt_ptr, const double* dm, double* vk,
                         int n_dm, int nao, int hermi, double tol, int screening_mode,
                         int nthreads, int regime_override,
                         jk::JKStats* stats) {
    auto* opt = static_cast<jk::DirectJKOpt*>(opt_ptr);
    if (!opt) return -1;
    const int isa = boost_get_isa();
    if (isa == 2) {
        return jk::run_build_k_avx512(*opt, dm, vk, n_dm, nao, hermi, tol, screening_mode,
                                      nthreads, regime_override, stats);
    }
    return jk::run_build_k_avx2(*opt, dm, vk, n_dm, nao, hermi, tol, screening_mode,
                                nthreads, regime_override, stats);
}

} // extern "C"
