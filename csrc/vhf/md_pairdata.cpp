#include "md.h"
#include <omp.h>

namespace md {

#define Ex_at(i,j,t)    Ex[(i)*stride1+(j)*stride2+t]
#define Ey_at(i,j,t)    Ey[(i)*stride1+(j)*stride2+t]
#define Ez_at(i,j,t)    Ez[(i)*stride1+(j)*stride2+t]

static inline __attribute__((always_inline))
void get_E_cart_components(double *Ecart, int li, int lj, double ai, double aj,
                           double *Ra, double *Rb)
{
        double aij = ai + aj;
        double xixj = Ra[0] - Rb[0];
        double yiyj = Ra[1] - Rb[1];
        double zizj = Ra[2] - Rb[2];
        double theta_ij = ai * aj / aij;
        double Kab = exp(-theta_ij * (xixj*xixj + yiyj*yiyj + zizj*zizj));
        double Xp = (ai * Ra[0] + aj * Rb[0]) / aij;
        double Yp = (ai * Ra[1] + aj * Rb[1]) / aij;
        double Zp = (ai * Ra[2] + aj * Rb[2]) / aij;
        double Xpa = Xp - Ra[0];
        double Ypa = Yp - Ra[1];
        double Zpa = Zp - Ra[2];
        double Xpb = Xp - Rb[0];
        double Ypb = Yp - Rb[1];
        double Zpb = Zp - Rb[2];
        int lij = li + lj;
        int stride2 = lij+1;
        int stride1 = (lj+1) * stride2;
        int Ex_size = (li+1) * stride1;
        double *Ex = Ecart;
        double *Ey = Ex + Ex_size;
        double *Ez = Ey + Ex_size;
        int i, j, t;
        double fac, fac1;

        Ex_at(0,0,0) = 1.;
        Ey_at(0,0,0) = 1.;
        Ez_at(0,0,0) = Kab;
        for (t = 1; t <= lij; t++) {
                Ex_at(0,0,t) = 0.;
                Ey_at(0,0,t) = 0.;
                Ez_at(0,0,t) = 0.;
        }

        for (j = 1; j <= lj; j++) {
                Ex_at(0,j,0) = Xpb * Ex_at(0,j-1,0) + Ex_at(0,j-1,1);
                Ey_at(0,j,0) = Ypb * Ey_at(0,j-1,0) + Ey_at(0,j-1,1);
                Ez_at(0,j,0) = Zpb * Ez_at(0,j-1,0) + Ez_at(0,j-1,1);
                for (t = 1; t <= lij; t++) {
                        fac = j/(2*aij*t);
                        Ex_at(0,j,t) = fac * Ex_at(0,j-1,t-1);
                        Ey_at(0,j,t) = fac * Ey_at(0,j-1,t-1);
                        Ez_at(0,j,t) = fac * Ez_at(0,j-1,t-1);
                }
        }

        for (i = 1; i <= li; i++) {
                Ex_at(i,0,0) = Xpa * Ex_at(i-1,0,0) + Ex_at(i-1,0,1);
                Ey_at(i,0,0) = Ypa * Ey_at(i-1,0,0) + Ey_at(i-1,0,1);
                Ez_at(i,0,0) = Zpa * Ez_at(i-1,0,0) + Ez_at(i-1,0,1);
                for (t = 1; t <= lij; t++) {
                        fac = i/(2*aij*t);
                        Ex_at(i,0,t) = fac * Ex_at(i-1,0,t-1);
                        Ey_at(i,0,t) = fac * Ey_at(i-1,0,t-1);
                        Ez_at(i,0,t) = fac * Ez_at(i-1,0,t-1);
                }
        }

        for (i = 1; i <= li; i++) {
                for (j = 1; j <= lj; j++) {
                        Ex_at(i,j,0) = Xpb * Ex_at(i,j-1,0) + Ex_at(i,j-1,1);
                        Ey_at(i,j,0) = Ypb * Ey_at(i,j-1,0) + Ey_at(i,j-1,1);
                        Ez_at(i,j,0) = Zpb * Ez_at(i,j-1,0) + Ez_at(i,j-1,1);
                        for (t = 1; t <= lij; t++) {
                                fac = i/(2*aij*t);
                                fac1 = j/(2*aij*t);
                                Ex_at(i,j,t) = fac*Ex_at(i-1,j,t-1) + fac1*Ex_at(i,j-1,t-1);
                                Ey_at(i,j,t) = fac*Ey_at(i-1,j,t-1) + fac1*Ey_at(i,j-1,t-1);
                                Ez_at(i,j,t) = fac*Ez_at(i-1,j,t-1) + fac1*Ez_at(i,j-1,t-1);
                        }
                }
        }
}

// Shape of E tensor is [:li+lj,:li,:lj]
static inline __attribute__((always_inline))
void make_E_tensor(double *Et, int li, int lj, double ai, double aj,
                  double *Ra, double *Rb, double *buf)
{
        get_E_cart_components(buf, li, lj, ai, aj, Ra, Rb);
        int lij = li + lj;
        int stride2 = lij+1;
        int stride1 = (lj+1) * stride2;
        int Ex_size = (li+1) * stride1;
        double *Ex = buf;
        double *Ey = Ex + Ex_size;
        double *Ez = Ey + Ex_size;
        int t, u, v, n;
        int ix, iy, iz;
        int jx, jy, jz;

        n = 0;
        // products subject to t+u+v <= li+lj
        for (t = 0; t <= lij; t++) {
        for (u = 0; u <= lij-t; u++) {
        for (v = 0; v <= lij-t-u; v++) {
                for (ix = li; ix >= 0; ix--) {
                for (iy = li-ix; iy >= 0; iy--) {
                        iz = li - ix - iy;
                        for (jx = lj; jx >= 0; jx--) {
                        for (jy = lj-jx; jy >= 0; jy--) {
                                jz = lj - jx - jy;
                                Et[n] = Ex_at(ix,jx,t) * Ey_at(iy,jy,u) * Ez_at(iz,jz,v);
                                n++;
                        } }
                } }
        } } }
}

// Constant shell orders let the compiler fold zero components and
// unroll the E construction for the common s and p shell pairs.
static void get_E_tensor(double *Et, int li, int lj, double ai, double aj,
                  double *Ra, double *Rb, double *buf)
{
        if (li <= 1 && lj <= 1) {
                switch (2*li+lj) {
                case 0: make_E_tensor(Et, 0, 0, ai, aj, Ra, Rb, buf); return;
                case 1: make_E_tensor(Et, 0, 1, ai, aj, Ra, Rb, buf); return;
                case 2: make_E_tensor(Et, 1, 0, ai, aj, Ra, Rb, buf); return;
                case 3: make_E_tensor(Et, 1, 1, ai, aj, Ra, Rb, buf); return;
                }
        }
        make_E_tensor(Et, li, lj, ai, aj, Ra, Rb, buf);
}


// libcint stores coefficients by contraction, with s and p angular
// normalization factored out.
static double angular_factor(int l)
{
        if (l == 0) return jk::kSpFac0;
        if (l == 1) return jk::kSpFac1;
        return 1.;
}

// Coulomb norms of Hermite derivatives at a common product center.
// (tuv|tuv) = 2*pi^2.5 / (p^2 sqrt(2p)) * p^n * (2t-1)!!(2u-1)!!(2v-1)!!/(2n+1).
static void hermite_norm(double *norm, int l, double p)
{
        double df[2*jk::kMaxL+1];
        df[0] = 1.;
        for (int i = 1; i <= l; ++i) df[i] = df[i-1] * (2*i-1) * p;
        double f = jk::k2Pi52 / (p*p*sqrt(2*p));
        for (int t = 0; t <= l; t++)
        for (int u = 0; u <= l-t; u++)
        for (int v = 0; v <= l-t-u; v++)
                *norm++ = sqrt(f * df[t]*df[u]*df[v] / (2*(t+u+v)+1));
}

static inline double square(double x) { return x*x; }

// Exact Coulomb norm squared through degree two, divided by (s|s).
// Completing the square for the trace of the second derivatives
// avoids cancellation with the monopole.
static inline double low_norm2(const double *e, int n, int l, double p)
{
        if (l == 0) return square(e[0]);
        if (l == 1)
                return square(e[0]) + (p/3)*(square(e[n])+square(e[2*n])+square(e[3*n]));
        // Packed components: 1, z, zz, y, yz, yy, x, xz, xy, xx.
        double tr = e[2*n] + e[5*n] + e[9*n];
        double first = square(e[n]) + square(e[3*n]) + square(e[6*n]);
        double diag = square(e[2*n]) + square(e[5*n]) + square(e[9*n]);
        double mixed = square(e[4*n]) + square(e[7*n]) + square(e[8*n]);
        return square(e[0]-p*tr/3) + (p/3)*first
             + (p*p/5)*(2*diag + mixed + (4./9.)*square(tr));
}

void cache_Et_dot_dm(MDPair *pairs, double *c2s_norm, double *Et_dm, double *dm,
                     MDRow *rows, int *ao_loc,
                     int *bas, int nbas, double *env, int nthreads)
{
        int l2 = 2*jk::kMaxL;
        int Et_size = (l2+1)*(l2+2)*(l2+3)/6*jk::kMaxNcart*jk::kMaxNcart;
        int Ex_size = (2*jk::kMaxL+1)*(jk::kMaxL+1)*(jk::kMaxL+1);
        size_t stride = Et_size + 3*Ex_size;
        std::unique_ptr<double[]> work(new double[stride * nthreads]);
        size_t nao = ao_loc[nbas];
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
        for (int ish = 0; ish < nbas; ish++) {
                double *Et = work.get() + omp_get_thread_num()*stride;
                double *buf = Et + Et_size;
                MDPair *row = pairs + rows[ish].pair;
                double *rho = Et_dm + rows[ish].loc;
                int li = bas[ish*BAS_SLOTS+ANG_OF];
                int iprim = bas[ish*BAS_SLOTS+NPRIM_OF];
                int ictr = bas[ish*BAS_SLOTS+NCTR_OF];
                int i0 = ao_loc[ish];
                double *ai = env + bas[ish*BAS_SLOTS+PTR_EXP];
                double *ci = env + bas[ish*BAS_SLOTS+PTR_COEFF];
                double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                for (int jsh = 0; jsh <= ish; jsh++) {
                        int lj = bas[jsh*BAS_SLOTS+ANG_OF];
                        int jprim = bas[jsh*BAS_SLOTS+NPRIM_OF];
                        int jctr = bas[jsh*BAS_SLOTS+NCTR_OF];
                        int j0 = ao_loc[jsh];
                        double *aj = env + bas[jsh*BAS_SLOTS+PTR_EXP];
                        double *cj = env + bas[jsh*BAS_SLOTS+PTR_COEFF];
                        double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                        int lij = li + lj;
                        double fac_sp = angular_factor(li) * angular_factor(lj);
                        int nfi = (li + 1) * (li + 2) / 2;
                        int nfj = (lj + 1) * (lj + 2) / 2;
                        int Et_len = (lij + 1) * (lij + 2) * (lij + 3) / 6;
                        for (int ip = 0; ip < iprim; ip++) {
                        for (int jp = 0; jp < jprim; jp++) {
                                get_E_tensor(Et, li, lj, ai[ip], aj[jp], ri, rj, buf);
                                // Contract the AO density once per primitive pair, then
                                // apply E to a contiguous Cartesian block.
                                double block[jk::kMaxNcart*jk::kMaxNcart];
                                int nc = nfi*nfj;
                                for (int n = 0; n < nc; ++n) block[n] = 0.;
                                double max_cc = 0.;
                                for (int ic = 0; ic < ictr; ic++) {
                                for (int jc = 0; jc < jctr; jc++) {
                                        double cc = fac_sp * ci[ic*iprim+ip] * cj[jc*jprim+jp];
                                        max_cc = std::max(max_cc, fabs(cc));
                                        double *pdm = dm + (j0+jc*nfj)*nao + i0+ic*nfi;
                                        for (int i = 0; i < nfi; i++)
                                        for (int j = 0; j < nfj; j++)
                                                block[i*nfj+j] += cc * pdm[j*nao+i];
                                } }
                                MDPair *pair = row++;
                                double p = ai[ip] + aj[jp];
                                pair->a = p;
                                for (int k = 0; k < 3; k++)
                                        pair->r[k] = ri[k] + (rj[k]-ri[k]) * (aj[jp]/p);
                                double sym = ish == jsh ? .5 : 1.;
                                // 1/(p*q*sqrt(p+q)) = (p*q)^(-3/2)/sqrt(1/p+1/q).
                                pair->scale = sym / (p*sqrt(p));
                                pair->loc = rho - Et_dm;
                                pair->l = lij;

                                double d = 0., b = 0.;
                                if (lij <= 2) {
                                        double f = jk::k2Pi52 / (p*p*sqrt(2*p));
                                        for (int t = 0; t < Et_len; ++t) {
                                                double sum = 0.;
                                                for (int n = 0; n < nc; ++n)
                                                        sum += Et[t*nc+n] * block[n];
                                                rho[t] = sum;
                                        }
                                        for (int n = 0; n < nc; ++n) {
                                                double norm = low_norm2(Et+n, nc, lij, p);
                                                b = std::max(b, norm);
                                        }
                                        b = sqrt(f*b);
                                        d = sqrt(f*low_norm2(rho, 1, lij, p));
                                        for (int t = 0; t < Et_len; ++t) rho[t] *= pair->scale;
                                } else {
                                        // Triangle inequalities bound both the largest output AO
                                        // and the entire contracted density of this primitive pair.
                                        hermite_norm(buf, lij, p);
                                        // Bound each Cartesian component before taking a
                                        // maximum. Different Hermite terms generally peak
                                        // on different AOs.
                                        double bounds[jk::kMaxNcart*jk::kMaxNcart];
                                        for (int n = 0; n < nfi*nfj; ++n) bounds[n] = 0.;
                                        for (int t = 0; t < Et_len; ++t) {
                                                double sum = 0.;
                                                for (int n = 0; n < nc; ++n) {
                                                        double e = Et[t*nc+n];
                                                        sum += e * block[n];
                                                        bounds[n] += fabs(e) * buf[t];
                                                }
                                                d += fabs(sum) * buf[t];
                                                rho[t] = sum * pair->scale;
                                        }
                                        for (int n = 0; n < nfi*nfj; ++n)
                                                b = std::max(b, bounds[n]);
                                }
                                pair->density = 2 * sym * d;
                                pair->bound = b * max_cc * c2s_norm[li] * c2s_norm[lj] * iprim * jprim;
                                rho += Et_len;
                        } }
                }
        }
}

void jengine_dot_Et(double *vj, double *jvec,
                    MDRow *rows, int *ao_loc,
                    int *bas, int nbas, double *env, int nthreads)
{
        int l2 = 2*jk::kMaxL;
        int Et_size = (l2+1)*(l2+2)*(l2+3)/6*jk::kMaxNcart*jk::kMaxNcart;
        int Ex_size = (2*jk::kMaxL+1)*(jk::kMaxL+1)*(jk::kMaxL+1);
        size_t stride = Et_size + 3*Ex_size;
        std::unique_ptr<double[]> work(new double[stride * nthreads]);

        size_t nao = ao_loc[nbas];
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
        for (int ish = 0; ish < nbas; ish++) {
                double *Et = work.get() + omp_get_thread_num()*stride;
                double *buf = Et + Et_size;
                double *jvec_ij = jvec + rows[ish].loc;
                int li = bas[ish*BAS_SLOTS+ANG_OF];
                int iprim = bas[ish*BAS_SLOTS+NPRIM_OF];
                int ictr = bas[ish*BAS_SLOTS+NCTR_OF];
                int i0 = ao_loc[ish];
                double *ai = env + bas[ish*BAS_SLOTS+PTR_EXP];
                double *ci = env + bas[ish*BAS_SLOTS+PTR_COEFF];
                double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                for (int jsh = 0; jsh <= ish; jsh++) {
                        int lj = bas[jsh*BAS_SLOTS+ANG_OF];
                        int jprim = bas[jsh*BAS_SLOTS+NPRIM_OF];
                        int jctr = bas[jsh*BAS_SLOTS+NCTR_OF];
                        int j0 = ao_loc[jsh];
                        double *aj = env + bas[jsh*BAS_SLOTS+PTR_EXP];
                        double *cj = env + bas[jsh*BAS_SLOTS+PTR_COEFF];
                        double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                        int lij = li + lj;
                        double fac_sp = angular_factor(li) * angular_factor(lj);
                        int nfi = (li + 1) * (li + 2) / 2;
                        int nfj = (lj + 1) * (lj + 2) / 2;
                        int Et_len = (lij + 1) * (lij + 2) * (lij + 3) / 6;
                        for (int ip = 0; ip < iprim; ip++) {
                        for (int jp = 0; jp < jprim; jp++) {
                                // The screened-out primitive products have no potential.
                                int k = 0;
                                while (k < Et_len && jvec_ij[k] == 0.) ++k;
                                if (k == Et_len) {
                                        jvec_ij += Et_len;
                                        continue;
                                }
                                get_E_tensor(Et, li, lj, ai[ip], aj[jp], ri, rj, buf);
                                // Transform the potential once per primitive pair.
                                // All contraction pairs share this Cartesian block.
                                int nc = nfi*nfj;
                                double block[jk::kMaxNcart*jk::kMaxNcart];
                                for (int n = 0; n < nc; ++n) block[n] = 0.;
                                for (int t = 0; t < Et_len; ++t)
                                for (int n = 0; n < nc; ++n)
                                        block[n] += Et[t*nc+n] * jvec_ij[t];
                                for (int ic = 0; ic < ictr; ic++) {
                                for (int jc = 0; jc < jctr; jc++) {
                                        double cc = fac_sp * ci[ic*iprim+ip] * cj[jc*jprim+jp];
                                        double *pj = vj + (i0+ic*nfi)*nao + j0+jc*nfj;
                                        for (int i = 0; i < nfi; i++)
                                        for (int j = 0; j < nfj; j++)
                                                pj[i*nao+j] += cc * block[i*nfj+j];
                                } }
                                jvec_ij += Et_len;
                        } }
                }
        }
}

} // namespace md
