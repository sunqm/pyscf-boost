// Baseline x86-64 CPUID dispatcher & C ABI entry points.
// Compiled WITHOUT -mavx2 or -mavx512f so module load never SIGILLs on any x86-64 host.
#include "jk_data.h"
#include <cstdlib>
#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
#define JK_EXPORT __attribute__((visibility("default")))
#else
#define JK_EXPORT
#endif

namespace {

// Returns 0 = unsupported, 1 = AVX2+FMA3, 2 = AVX-512
int detect_isa_once() {
    static int cached = -1;
    if (cached >= 0) return cached;

    __builtin_cpu_init();
    const bool has_avx2 = __builtin_cpu_supports("avx2") &&
                          __builtin_cpu_supports("fma") &&
                          __builtin_cpu_supports("bmi2");
    const bool has_avx512 = has_avx2 &&
                            __builtin_cpu_supports("avx512f") &&
                            __builtin_cpu_supports("avx512dq") &&
                            __builtin_cpu_supports("avx512vl") &&
                            __builtin_cpu_supports("avx512bw");

    const char* env_isa = std::getenv("PYSCF_JK_ISA");
    if (env_isa && env_isa[0] != '\0') {
        if (std::strcmp(env_isa, "avx2") == 0 && has_avx2) {
            cached = 1;
            return cached;
        }
        if (std::strcmp(env_isa, "avx512") == 0 && has_avx512) {
            cached = 2;
            return cached;
        }
    }
    if (has_avx512) cached = 2;
    else if (has_avx2) cached = 1;
    else cached = 0;
    return cached;
}

int query_runtime_isa() {
    // Allow PYSCF_JK_ISA override dynamically in tests without reloading .so
    const char* env_isa = std::getenv("PYSCF_JK_ISA");
    if (env_isa && env_isa[0] != '\0') {
        __builtin_cpu_init();
        const bool has_avx2 = __builtin_cpu_supports("avx2") &&
                              __builtin_cpu_supports("fma") &&
                              __builtin_cpu_supports("bmi2");
        const bool has_avx512 = has_avx2 &&
                                __builtin_cpu_supports("avx512f") &&
                                __builtin_cpu_supports("avx512dq") &&
                                __builtin_cpu_supports("avx512vl") &&
                                __builtin_cpu_supports("avx512bw");
        if (std::strcmp(env_isa, "avx2") == 0) return has_avx2 ? 1 : 0;
        if (std::strcmp(env_isa, "avx512") == 0) return has_avx512 ? 2 : 0;
    }
    return detect_isa_once();
}

} // namespace

extern "C" {

JK_EXPORT int jk_has_supported_isa() {
    return query_runtime_isa() > 0 ? 1 : 0;
}

JK_EXPORT int jk_active_isa() {
    return query_runtime_isa();
}

JK_EXPORT void* jk_create_vhfopt(int natm, const int* atm, int nbas, const int* bas,
                                 int nenv, const double* env, int cart,
                                 size_t l2_bytes_override, int enable_sp_fusion,
                                 int enable_spatial_sort) {
    int isa = query_runtime_isa();
    if (isa <= 0) return nullptr;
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
    if (out_max_bound) *out_max_bound = (opt->n_groups > 0) ? opt->group_suf_max_b[0] : 0.0;
}

JK_EXPORT int jk_build_k(void* opt_ptr, const double* dm, double* vk,
                         int n_dm, int nao, int hermi, double tol, int screening_mode,
                         int nthreads, int regime_override, jk::JKStats* stats) {
    auto* opt = static_cast<jk::DirectJKOpt*>(opt_ptr);
    if (!opt) return -1;
    int isa = query_runtime_isa();
    if (isa == 2) {
        return jk::run_build_k_avx512(*opt, dm, vk, n_dm, nao, hermi, tol, screening_mode,
                                      nthreads, regime_override, stats);
    } else if (isa == 1) {
        return jk::run_build_k_avx2(*opt, dm, vk, n_dm, nao, hermi, tol, screening_mode,
                                    nthreads, regime_override, stats);
    }
    return -2;
}

} // extern "C"
