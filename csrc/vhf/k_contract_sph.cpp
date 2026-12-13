// 55 unrolled canonical !diag hermi==1 spherical K contraction templates.
#include "jk_data.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>

namespace jk {
namespace {

template <int NI, int NJ, int NK, int NL>
static void k_contract_sph_tpl(const double* __restrict__ eri,
                               const double* __restrict__ D_int,
                               double* __restrict__ K_out,
                               int nao, int n_dm, int hermi,
                               int oi, int oj, int ok, int ol,
                               bool diag_ab, bool diag_cd, bool diag_abcd) {
    if (__builtin_expect(diag_ab || diag_cd || diag_abcd || hermi == 0 || n_dm > 2, 0)) {
        contract_k_general(eri, D_int, K_out, nao, n_dm, hermi,
                           oi, oj, ok, ol, NI, NJ, NK, NL, diag_ab, diag_cd, diag_abcd);
        return;
    }
    const size_t mat_sz = size_t(nao) * size_t(nao);
    if constexpr (NI == 1 && NJ == 1 && NK == 1 && NL == 1) {
        const double v = eri[0];
        for (int h = 0; h < n_dm; ++h) {
            const double* __restrict__ Dh = D_int + size_t(h) * mat_sz;
            double* __restrict__ Kh = K_out + size_t(h) * mat_sz;
            Kh[size_t(oi) * nao + ok] += v * Dh[size_t(oj) * nao + ol];
            Kh[size_t(oj) * nao + ok] += v * Dh[size_t(oi) * nao + ol];
            Kh[size_t(oi) * nao + ol] += v * Dh[size_t(oj) * nao + ok];
            Kh[size_t(oj) * nao + ol] += v * Dh[size_t(oi) * nao + ok];
        }
        return;
    }
    for (int h = 0; h < n_dm; ++h) {
        const double* __restrict__ Dh = D_int + size_t(h) * mat_sz;
        double* __restrict__ Kh = K_out + size_t(h) * mat_sz;
        alignas(32) double d_jl[NJ * NL], d_il[NI * NL], d_jk[NJ * NK], d_ik[NI * NK];
        alignas(32) double k_ik[NI * NK] = {0.0}, k_jk[NJ * NK] = {0.0};
        alignas(32) double k_il[NI * NL] = {0.0}, k_jl[NJ * NL] = {0.0};
        #pragma GCC unroll 8
        for (int b = 0; b < NJ; ++b) {
            const double* __restrict__ r = Dh + size_t(oj + b) * nao;
            #pragma GCC unroll 8
            for (int d = 0; d < NL; ++d) d_jl[b * NL + d] = r[ol + d];
            #pragma GCC unroll 8
            for (int c = 0; c < NK; ++c) d_jk[b * NK + c] = r[ok + c];
        }
        #pragma GCC unroll 8
        for (int a = 0; a < NI; ++a) {
            const double* __restrict__ r = Dh + size_t(oi + a) * nao;
            #pragma GCC unroll 8
            for (int d = 0; d < NL; ++d) d_il[a * NL + d] = r[ol + d];
            #pragma GCC unroll 8
            for (int c = 0; c < NK; ++c) d_ik[a * NK + c] = r[ok + c];
        }
        for (int a = 0; a < NI; ++a) {
            const double* __restrict__ di_l = d_il + a * NL;
            const double* __restrict__ di_k = d_ik + a * NK;
            double* __restrict__ ki_k = k_ik + a * NK;
            double* __restrict__ ki_l = k_il + a * NL;
            for (int b = 0; b < NJ; ++b) {
                const double* __restrict__ e_ab = eri + (a * NJ + b) * (NK * NL);
                const double* __restrict__ dj_l = d_jl + b * NL;
                const double* __restrict__ dj_k = d_jk + b * NK;
                double* __restrict__ kj_k = k_jk + b * NK;
                double* __restrict__ kj_l = k_jl + b * NL;
                #pragma GCC unroll 8
                for (int c = 0; c < NK; ++c) {
                    const double* __restrict__ e_abc = e_ab + c * NL;
                    const double djk_c = dj_k[c];
                    const double dik_c = di_k[c];
                    double s1 = 0.0, s2 = 0.0;
                    #pragma GCC unroll 8
                    for (int d = 0; d < NL; ++d) {
                        const double v = e_abc[d];
                        s1 = std::fma(v, dj_l[d], s1);
                        s2 = std::fma(v, di_l[d], s2);
                        ki_l[d] = std::fma(v, djk_c, ki_l[d]);
                        kj_l[d] = std::fma(v, dik_c, kj_l[d]);
                    }
                    ki_k[c] += s1;
                    kj_k[c] += s2;
                }
            }
        }
        #pragma GCC unroll 8
        for (int a = 0; a < NI; ++a) {
            double* __restrict__ r = Kh + size_t(oi + a) * nao;
            #pragma GCC unroll 8
            for (int c = 0; c < NK; ++c) r[ok + c] += k_ik[a * NK + c];
            #pragma GCC unroll 8
            for (int d = 0; d < NL; ++d) r[ol + d] += k_il[a * NL + d];
        }
        #pragma GCC unroll 8
        for (int b = 0; b < NJ; ++b) {
            double* __restrict__ r = Kh + size_t(oj + b) * nao;
            #pragma GCC unroll 8
            for (int c = 0; c < NK; ++c) r[ok + c] += k_jk[b * NK + c];
            #pragma GCC unroll 8
            for (int d = 0; d < NL; ++d) r[ol + d] += k_jl[b * NL + d];
        }
    }
}

} // namespace

const ContractKSphFn kContractKSphTable[55] = {
    k_contract_sph_tpl<1,1,1,1>,
    k_contract_sph_tpl<3,1,1,1>,
    k_contract_sph_tpl<3,1,3,1>,
    k_contract_sph_tpl<3,3,1,1>,
    k_contract_sph_tpl<3,3,3,1>,
    k_contract_sph_tpl<3,3,3,3>,
    k_contract_sph_tpl<5,1,1,1>,
    k_contract_sph_tpl<5,1,3,1>,
    k_contract_sph_tpl<5,1,3,3>,
    k_contract_sph_tpl<5,1,5,1>,
    k_contract_sph_tpl<5,3,1,1>,
    k_contract_sph_tpl<5,3,3,1>,
    k_contract_sph_tpl<5,3,3,3>,
    k_contract_sph_tpl<5,3,5,1>,
    k_contract_sph_tpl<5,3,5,3>,
    k_contract_sph_tpl<5,5,1,1>,
    k_contract_sph_tpl<5,5,3,1>,
    k_contract_sph_tpl<5,5,3,3>,
    k_contract_sph_tpl<5,5,5,1>,
    k_contract_sph_tpl<5,5,5,3>,
    k_contract_sph_tpl<5,5,5,5>,
    k_contract_sph_tpl<7,1,1,1>,
    k_contract_sph_tpl<7,1,3,1>,
    k_contract_sph_tpl<7,1,3,3>,
    k_contract_sph_tpl<7,1,5,1>,
    k_contract_sph_tpl<7,1,5,3>,
    k_contract_sph_tpl<7,1,5,5>,
    k_contract_sph_tpl<7,1,7,1>,
    k_contract_sph_tpl<7,3,1,1>,
    k_contract_sph_tpl<7,3,3,1>,
    k_contract_sph_tpl<7,3,3,3>,
    k_contract_sph_tpl<7,3,5,1>,
    k_contract_sph_tpl<7,3,5,3>,
    k_contract_sph_tpl<7,3,5,5>,
    k_contract_sph_tpl<7,3,7,1>,
    k_contract_sph_tpl<7,3,7,3>,
    k_contract_sph_tpl<7,5,1,1>,
    k_contract_sph_tpl<7,5,3,1>,
    k_contract_sph_tpl<7,5,3,3>,
    k_contract_sph_tpl<7,5,5,1>,
    k_contract_sph_tpl<7,5,5,3>,
    k_contract_sph_tpl<7,5,5,5>,
    k_contract_sph_tpl<7,5,7,1>,
    k_contract_sph_tpl<7,5,7,3>,
    k_contract_sph_tpl<7,5,7,5>,
    k_contract_sph_tpl<7,7,1,1>,
    k_contract_sph_tpl<7,7,3,1>,
    k_contract_sph_tpl<7,7,3,3>,
    k_contract_sph_tpl<7,7,5,1>,
    k_contract_sph_tpl<7,7,5,3>,
    k_contract_sph_tpl<7,7,5,5>,
    k_contract_sph_tpl<7,7,7,1>,
    k_contract_sph_tpl<7,7,7,3>,
    k_contract_sph_tpl<7,7,7,5>,
    k_contract_sph_tpl<7,7,7,7>
};

} // namespace jk
