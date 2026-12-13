#include <stdint.h>
#include <stdlib.h>
#include "simd.h"
#include "vhf.h"

#define AO_BLOCKSIZE    64

void MD_jk_kernel_simd(MDIntEnvVars *envs, JKMatrix *jk, int *shl_quartets, __MD *buf);

static int build_j_group(MDIntEnvVars *envs, JKMatrix *jk, int *shls_slice,
                         int *ao_loc, double *q_cond, double *dm_cond, double cutoff)
{
        int *bas = envs->bas;
        int nbas = envs->nbas;

        // the first shell-quartet in the bin
        int ish0 = shls_slice[0];
        int ish1 = shls_slice[1];
        int jsh0 = shls_slice[2];
        int jsh1 = shls_slice[3];
        int ksh0 = shls_slice[4];
        int ksh1 = shls_slice[5];
        int lsh0 = shls_slice[6];
        int lsh1 = shls_slice[7];
        int li = bas[ish0*BAS_SLOTS+ANG_OF];
        int lj = bas[jsh0*BAS_SLOTS+ANG_OF];
        int lk = bas[ksh0*BAS_SLOTS+ANG_OF];
        int ll = bas[lsh0*BAS_SLOTS+ANG_OF];
        int iprim = bas[ish0*BAS_SLOTS+NPRIM_OF];
        int jprim = bas[jsh0*BAS_SLOTS+NPRIM_OF];
        int kprim = bas[ksh0*BAS_SLOTS+NPRIM_OF];
        int lprim = bas[lsh0*BAS_SLOTS+NPRIM_OF];
        int lij = li + lj;
        int lkl = lk + ll;
        int l4 = lij + lkl;
        int di = ao_loc[ish0+1] - ao_loc[ish0];
        int dj = ao_loc[jsh0+1] - ao_loc[jsh0];
        int dk = ao_loc[ksh0+1] - ao_loc[ksh0];
        int dl = ao_loc[lsh0+1] - ao_loc[lsh0];
        int Et_ij_len = (lij + 1) * (lij + 2) * (lij + 3) / 6;
        int Et_kl_len = (lkl + 1) * (lkl + 2) * (lkl + 3) / 6;
        int Et_ij_lenp = Et_ij_len * iprim * jprim;
        int Et_kl_lenp = Et_kl_len * kprim * lprim;
        int size = 2 * (RT_SIZE(l4) + Et_ij_lenp + Et_kl_lenp);
        __MD *buf = _mm_malloc(sizeof(__MD)*size, sizeof(__MD));
        if (!buf) return -1;

        int basblk_i = MAX(AO_BLOCKSIZE/di, 4);
        int basblk_j = MAX(AO_BLOCKSIZE/dj, 4);
        int basblk_k = MAX(AO_BLOCKSIZE/dk, 4);
        int basblk_l = MAX(AO_BLOCKSIZE/dl, 4);
        int _ish0, _jsh0, _ksh0, _lsh0, _ish1, _jsh1, _ksh1, _lsh1;

        int count = 0;
        int shl_quartets[4*SIMDD];
        for (_ish0 = ish0; _ish0 < ish1; _ish0+=basblk_i) {
                _ish1 = MIN(_ish0+basblk_i, ish1);
                jsh1 = MIN(shls_slice[3], _ish1);
                ksh1 = MIN(shls_slice[5], _ish1);
        for (_jsh0 = jsh0; _jsh0 < jsh1; _jsh0+=basblk_j) {
                _jsh1 = MIN(_jsh0+basblk_j, jsh1);
        for (_ksh0 = ksh0; _ksh0 < ksh1; _ksh0+=basblk_k) {
                _ksh1 = MIN(_ksh0+basblk_k, ksh1);
                lsh1 = MIN(shls_slice[7], _ksh1);
        for (_lsh0 = lsh0; _lsh0 < lsh1; _lsh0+=basblk_l) {
                _lsh1 = MIN(_lsh0+basblk_l, lsh1);
                for (int ish = _ish0; ish < _ish1; ish++) {
                for (int jsh = _jsh0; jsh < MIN(ish+1, _jsh1); jsh++) {
                        int bas_ij = ish * nbas + jsh;
                        double q_ij = q_cond[bas_ij];
                        for (int ksh = _ksh0; ksh < MIN(ish+1, _ksh1); ksh++) {
                        for (int lsh = _lsh0; lsh < MIN(ksh+1, _lsh1); lsh++) {
                                int bas_kl = ksh * nbas + lsh;
                                if (bas_ij < bas_kl) continue;

                                double q_kl = q_cond[bas_kl];
                                double q_ijkl = q_ij + q_kl;
                                if (q_ijkl < cutoff) continue;
                                double d_cutoff = cutoff - q_ijkl;
                                if ((dm_cond[jsh*nbas+ish] < d_cutoff) &&
                                    (dm_cond[lsh*nbas+ksh] < d_cutoff)) {
                                        continue;
                                }

                                shl_quartets[count*4+0] = ish;
                                shl_quartets[count*4+1] = jsh;
                                shl_quartets[count*4+2] = ksh;
                                shl_quartets[count*4+3] = lsh;
                                count++;
                                if (count == SIMDD) {
                                        MD_jk_kernel_simd(envs, jk, shl_quartets, buf);
                                        count = 0;
                                }
                        } }
                } }
        } } } }

        for (int i = 0; i < count; i++) {
                int ish = shl_quartets[i*4+0];
                int jsh = shl_quartets[i*4+1];
                int ksh = shl_quartets[i*4+2];
                int lsh = shl_quartets[i*4+3];
                MD_jk_kernel(envs, jk, ish, jsh, ksh, lsh, (double *)buf);
        }
        _mm_free(buf);
        return 0;
}

void cache_Et_dot_dm(double *, double *, int *, int *, double *, int *, int, double *);
void jengine_dot_Et(double *, double *, int *, int *, double *, int *, int, double *);

__attribute__((visibility("default")))
int md_build_j(double *vj, double *dm, int *groups, int ngroups, int *ao_loc,
               int *pair_loc, double *coeff, double *q_cond, double *dm_cond,
               double cutoff, int *bas, int nbas, double *env)
{
        MDIntEnvVars envs = {nbas, bas, env, pair_loc};
        size_t size = pair_loc[nbas*nbas];
        double *jvec = calloc(2*size, sizeof(double));
        if (!jvec) return -1;
        double *rho = jvec + size;
        JKMatrix jk = {jvec, rho};
        cache_Et_dot_dm(rho, dm, pair_loc, ao_loc, coeff, bas, nbas, env);
        for (int i = 0; i < ngroups; i++) {
        for (int j = 0; j <= i; j++) {
        for (int k = 0; k <= i; k++) {
        for (int l = 0; l <= k; l++) {
                int slice[] = {groups[i], groups[i+1], groups[j], groups[j+1],
                               groups[k], groups[k+1], groups[l], groups[l+1]};
                if (build_j_group(&envs, &jk, slice, ao_loc, q_cond, dm_cond, cutoff)) {
                        free(jvec);
                        return -1;
                }
        } } } }
        jengine_dot_Et(vj, jvec, pair_loc, ao_loc, coeff, bas, nbas, env);
        free(jvec);
        return 0;
}
