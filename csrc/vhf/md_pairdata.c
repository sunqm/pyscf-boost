#include <stdlib.h>
#include "vhf.h"

void get_E_tensor(double *Et, int li, int lj, double ai, double aj,
                  double *Ra, double *Rb, double *buf);

static void _make_ctr_coeff_offsets(int *offsets, int *bas, int nbas)
{
        for (int size = 0, ish = 0; ish < nbas; ish++) {
                int iprim = bas[ish*BAS_SLOTS+NPRIM_OF];
                int ictr = bas[ish*BAS_SLOTS+NCTR_OF];
                offsets[ish] = size;
                size += iprim*ictr;
        }
}

void cache_Et_dot_dm(double *Et_dm, double *dm,
                     int *jengine_loc, int *ao_loc, double *ctr_coef,
                     int *bas, int nbas, double *env)
{
        int l2 = 2*LMAX;
        int Et_size = (l2+1)*(l2+2)*(l2+3)/6*NCART_MAX*NCART_MAX;
        int Ex_size = (2*LMAX+1)*(LMAX+1)*(LMAX+1);
        double *Et = malloc(sizeof(double) * (Et_size+3*Ex_size));
        double *buf = Et + Et_size;

        int *ptr_coef = malloc(sizeof(int) * nbas);
        _make_ctr_coeff_offsets(ptr_coef, bas, nbas);

        size_t nao = ao_loc[nbas];
        for (int ish = 0; ish < nbas; ish++) {
                int li = bas[ish*BAS_SLOTS+ANG_OF];
                int iprim = bas[ish*BAS_SLOTS+NPRIM_OF];
                int ictr = bas[ish*BAS_SLOTS+NCTR_OF];
                int i0 = ao_loc[ish];
                double *ai = env + bas[ish*BAS_SLOTS+PTR_EXP];
                double *ci = ctr_coef + ptr_coef[ish];
                double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                for (int jsh = 0; jsh <= ish; jsh++) {
                        int lj = bas[jsh*BAS_SLOTS+ANG_OF];
                        int jprim = bas[jsh*BAS_SLOTS+NPRIM_OF];
                        int jctr = bas[jsh*BAS_SLOTS+NCTR_OF];
                        int j0 = ao_loc[jsh];
                        double *aj = env + bas[jsh*BAS_SLOTS+PTR_EXP];
                        double *cj = ctr_coef + ptr_coef[jsh];
                        double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                        double *rho = Et_dm + jengine_loc[ish*nbas+jsh];
                        int lij = li + lj;
                        int nfi = (li + 1) * (li + 2) / 2;
                        int nfj = (lj + 1) * (lj + 2) / 2;
                        int Et_len = (lij + 1) * (lij + 2) * (lij + 3) / 6;
                        for (int ip = 0; ip < iprim; ip++) {
                        for (int jp = 0; jp < jprim; jp++) {
                                get_E_tensor(Et, li, lj, ai[ip], aj[jp], ri, rj, buf);
                                for (int ic = 0; ic < ictr; ic++) {
                                for (int jc = 0; jc < jctr; jc++) {
                                        double cc = ci[ip*ictr+ic] * cj[jp*jctr+jc];
                                        double *pdm = dm + (j0+jc*nfj)*nao + i0+ic*nfi;
                                        for (int n = 0, t = 0; t < Et_len; t++) {
                                                double rho_t = 0.;
                                                for (int i = 0; i < nfi; i++) {
                                                for (int j = 0; j < nfj; j++, n++) {
                                                        rho_t += Et[n] * cc * pdm[j*nao+i];
                                                } }
                                                rho[t] += rho_t;
                                        }
                                } }
                                rho += Et_len;
                        } }
                }
        }
        free(Et);
        free(ptr_coef);
}

void jengine_dot_Et(double *vj, double *jvec,
                    int *jengine_loc, int *ao_loc, double *ctr_coef,
                    int *bas, int nbas, double *env)
{
        int l2 = 2*LMAX;
        int Et_size = (l2+1)*(l2+2)*(l2+3)/6*NCART_MAX*NCART_MAX;
        int Ex_size = (2*LMAX+1)*(LMAX+1)*(LMAX+1);
        double *Et = malloc(sizeof(double) * (Et_size+3*Ex_size));
        double *buf = Et + Et_size;

        int *ptr_coef = malloc(sizeof(int) * nbas);
        _make_ctr_coeff_offsets(ptr_coef, bas, nbas);

        size_t nao = ao_loc[nbas];
        for (int ish = 0; ish < nbas; ish++) {
                int li = bas[ish*BAS_SLOTS+ANG_OF];
                int iprim = bas[ish*BAS_SLOTS+NPRIM_OF];
                int ictr = bas[ish*BAS_SLOTS+NCTR_OF];
                int i0 = ao_loc[ish];
                double *ai = env + bas[ish*BAS_SLOTS+PTR_EXP];
                double *ci = ctr_coef + ptr_coef[ish];
                double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                for (int jsh = 0; jsh <= ish; jsh++) {
                        int lj = bas[jsh*BAS_SLOTS+ANG_OF];
                        int jprim = bas[jsh*BAS_SLOTS+NPRIM_OF];
                        int jctr = bas[jsh*BAS_SLOTS+NCTR_OF];
                        int j0 = ao_loc[jsh];
                        double *aj = env + bas[jsh*BAS_SLOTS+PTR_EXP];
                        double *cj = ctr_coef + ptr_coef[jsh];
                        double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                        double *jvec_ij = jvec + jengine_loc[ish*nbas+jsh];
                        int lij = li + lj;
                        int nfi = (li + 1) * (li + 2) / 2;
                        int nfj = (lj + 1) * (lj + 2) / 2;
                        int Et_len = (lij + 1) * (lij + 2) * (lij + 3) / 6;
                        for (int ip = 0; ip < iprim; ip++) {
                        for (int jp = 0; jp < jprim; jp++) {
                                get_E_tensor(Et, li, lj, ai[ip], aj[jp], ri, rj, buf);
                                for (int ic = 0; ic < ictr; ic++) {
                                for (int jc = 0; jc < jctr; jc++) {
                                        double cc = ci[ip*ictr+ic] * cj[jp*jctr+jc];
                                        double *pj = vj + (i0+ic*nfi)*nao + j0+jc*nfj;
                                        for (int n = 0, t = 0; t < Et_len; t++) {
                                                double fac = cc * jvec_ij[t];
                                                for (int i = 0; i < nfi; i++) {
                                                for (int j = 0; j < nfj; j++, n++) {
                                                        pj[i*nao+j] += Et[n] * fac;
                                                } }
                                        }
                                } }
                                jvec_ij += Et_len;
                        } }
                }
        }
        free(Et);
        free(ptr_coef);
}
