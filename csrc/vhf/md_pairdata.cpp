#include "md.h"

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

        // The 3D coefficient is Ex*Ey*Ez. Include the Gaussian overlap
        // prefactor Kab on just one axis so each product contains it once.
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
// unroll E for s through f pairs with total angular order up to three.
static void get_E_tensor(double *Et, int li, int lj, double ai, double aj,
                  double *Ra, double *Rb, double *buf)
{
        if (li+lj >= factorized_order) {
                get_E_cart_components(Et, li, lj, ai, aj, Ra, Rb);
                return;
        }
        switch (4*li+lj) {
        case  0: make_E_tensor(Et, 0, 0, ai, aj, Ra, Rb, buf); return;
        case  1: make_E_tensor(Et, 0, 1, ai, aj, Ra, Rb, buf); return;
        case  2: make_E_tensor(Et, 0, 2, ai, aj, Ra, Rb, buf); return;
        case  3: make_E_tensor(Et, 0, 3, ai, aj, Ra, Rb, buf); return;
        case  4: make_E_tensor(Et, 1, 0, ai, aj, Ra, Rb, buf); return;
        case  5: make_E_tensor(Et, 1, 1, ai, aj, Ra, Rb, buf); return;
        case  6: make_E_tensor(Et, 1, 2, ai, aj, Ra, Rb, buf); return;
        case  8: make_E_tensor(Et, 2, 0, ai, aj, Ra, Rb, buf); return;
        case  9: make_E_tensor(Et, 2, 1, ai, aj, Ra, Rb, buf); return;
        case 12: make_E_tensor(Et, 3, 0, ai, aj, Ra, Rb, buf); return;
        }
}


// Contract a high-order E tensor as three one-dimensional factors.
// For fixed x powers the Cartesian y,z components form contiguous rows.
// The same factors serve the two transforms and the geometry-only bound.
//
// backward  bound   input                         output
// false     false   Cartesian density block       Hermite density
// true      false   Hermite potential             Cartesian potential block
// true      true    Hermite Coulomb norms         per-AO-pair bounds using |E|
template<bool backward, bool bound = false>
static void project(int li, int lj, const double *E, const double *in, double *out)
{
        const int l = li + lj;
        const int stride = (li+1)*(lj+1)*(l+1);
        const int nfj = jk::ncart(lj);
        auto weight = [](double v) { return bound ? std::abs(v) : v; };
        if constexpr (!backward) std::fill_n(out, hermite_count(l), 0.);
        for (int ix = li; ix >= 0; --ix)
        for (int jx = lj; jx >= 0; --jx) {
                int mx = ix+jx, rem = l-mx;
                const double *ex = E + (ix*(lj+1)+jx)*(l+1);
                double yz[2*jk::kMaxL+1][2*jk::kMaxL+1];
                for (int u = 0; u <= rem; ++u)
                        std::fill_n(yz[u], rem-u+1, 0.);
                if constexpr (backward) {
                        for (int t = 0; t <= mx; ++t)
                        for (int u = 0; u <= rem; ++u) {
                                const double *row = in + hermite_offset(l,t,u,0);
                                for (int v = 0; v <= rem-u; ++v)
                                        yz[u][v] += weight(ex[t]) * row[v];
                        }
                }
                const int a = li-ix, b = lj-jx;
                for (int iz = 0; iz <= a; ++iz)
                for (int jz = 0; jz <= b; ++jz) {
                        const int iy = a-iz, jy = b-jz;
                        const int ij = (a*(a+1)/2 + iz)*nfj + b*(b+1)/2 + jz;
                        const double *ey = E + stride + (iy*(lj+1)+jy)*(l+1);
                        const double *ez = E + 2*stride + (iz*(lj+1)+jz)*(l+1);
                        double sum = 0.;
                        for (int u = 0; u <= iy+jy; ++u) {
                                if constexpr (backward) {
                                        double z = 0.;
                                        for (int v = 0; v <= iz+jz; ++v)
                                                z += yz[u][v] * weight(ez[v]);
                                        sum += z * weight(ey[u]);
                                } else {
                                        double d = in[ij] * ey[u];
                                        for (int v = 0; v <= iz+jz; ++v)
                                                yz[u][v] += d * ez[v];
                                }
                        }
                        if (backward) out[ij] = sum;
                }
                if constexpr (!backward) {
                        for (int t = 0; t <= mx; ++t)
                        for (int u = 0; u <= rem; ++u) {
                                double *row = out + hermite_offset(l,t,u,0);
                                for (int v = 0; v <= rem-u; ++v)
                                        row[v] += ex[t] * yz[u][v];
                        }
                }
        }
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

// The odd-parity block for one axis consists of x, xxx, xyy, xzz
// (and cyclic permutations). Complete the square against the trace.
static inline double odd_norm2(double x, double xxx, double xyy, double xzz, double p)
{
        double tr = 3*xxx + xyy + xzz;
        return (p/3)*square(x - (.6*p)*tr)
             + (p*p*p/7)*(6*square(xxx) + 2*(square(xyy)+square(xzz)) + .16*square(tr));
}

// Exact Coulomb norm squared through degree three, divided by (s|s).
// Completing the square for the trace of the second derivatives
// avoids cancellation with the monopole.
static inline double low_norm2(const double *e, int n, int l, double p)
{
        if (l == 0) return square(e[0]);
        if (l == 1)
                return square(e[0]) + (p/3)*(square(e[n])+square(e[2*n])+square(e[3*n]));
        if (l == 3) {
                double tr = e[2*n] + e[7*n] + e[16*n];
                double diag = square(e[2*n]) + square(e[7*n]) + square(e[16*n]);
                double mixed = square(e[5*n]) + square(e[11*n]) + square(e[13*n]);
                return square(e[0]-p*tr/3) + (p*p/5)*(2*diag + mixed + (4./9.)*square(tr))
                     + odd_norm2(e[n], e[3*n], e[8*n], e[17*n], p)
                     + odd_norm2(e[4*n], e[9*n], e[6*n], e[18*n], p)
                     + odd_norm2(e[10*n], e[19*n], e[12*n], e[15*n], p)
                     + (p*p*p/7)*square(e[14*n]);
        }
        // Packed components: 1, z, zz, y, yz, yy, x, xz, xy, xx.
        double tr = e[2*n] + e[5*n] + e[9*n];
        double first = square(e[n]) + square(e[3*n]) + square(e[6*n]);
        double diag = square(e[2*n]) + square(e[5*n]) + square(e[9*n]);
        double mixed = square(e[4*n]) + square(e[7*n]) + square(e[8*n]);
        return square(e[0]-p*tr/3) + (p/3)*first
             + (p*p/5)*(2*diag + mixed + (4./9.)*square(tr));
}

// A low-order dense tensor and all three high-order factors fit here.
constexpr int max_e = e_size(jk::kMaxL, jk::kMaxL);

void Et_dot_dm(MDPair *pairs, double *c2s_norm, double *Et_dm, double *jvec, double *dm,
               MDRow *rows, int *ao_loc,
               int *bas, int nbas, double *env, int nthreads, const PairBounds *cached, double pre_cutoff)
{
        size_t nao = ao_loc[nbas];
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
        for (int ish = nbas-1; ish >= 0; --ish) {
                double Et[max_e], buf[hermite_count(2*jk::kMaxL)];
                double max_b = 0., sum_d = 0.;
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
                                if (pre_cutoff > 0. && cached->bounds[row-pairs] < pre_cutoff) {
                                        ++row;
                                        rho += Et_len;
                                        continue;
                                }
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
                                // Always interpolate from the same center, even when
                                // shared-exponent shells are sorted in opposite orders.
                                const double *ra = ri >= rj ? ri : rj;
                                const double *rb = ri >= rj ? rj : ri;
                                const double f = (ri >= rj ? aj[jp] : ai[ip]) / p;
                                for (int k = 0; k < 3; k++)
                                        pair->r[k] = ra[k] + (rb[k]-ra[k]) * f;
                                // Each shell pair occurs once but a diagonal block
                                // already contains both AO orientations. Apply sym
                                // on both sides via scale, before Python forms
                                // 2*(J + J.T) to restore the two triangles.
                                double sym = ish == jsh ? .5 : 1.;
                                // 1/(p*q*sqrt(p+q)) = (p*q)^(-3/2)/sqrt(1/p+1/q).
                                pair->scale = sym / (p*sqrt(p));
                                pair->loc = rho - Et_dm;
                                pair->l = lij;

                                double d = 0., b = 0.;
                                if (lij < factorized_order) {
                                        double f = jk::k2Pi52 / (p*p*sqrt(2*p));
                                        for (int t = 0; t < Et_len; ++t) {
                                                double sum = 0.;
                                                for (int n = 0; n < nc; ++n)
                                                        sum += Et[t*nc+n] * block[n];
                                                rho[t] = sum;
                                        }
                                        if (!cached) {
                                                for (int n = 0; n < nc; ++n)
                                                        b = std::max(b, low_norm2(Et+n, nc, lij, p));
                                                b = sqrt(f*b);
                                        }
                                        d = sqrt(f*low_norm2(rho, 1, lij, p));
                                        for (int t = 0; t < Et_len; ++t) rho[t] *= pair->scale;
                                } else {
                                        hermite_norm(buf, lij, p);
                                        project<false>(li, lj, Et, block, rho);
                                        for (int t = 0; t < Et_len; ++t) {
                                                d += std::abs(rho[t]) * buf[t];
                                                rho[t] *= pair->scale;
                                        }
                                        if (!cached) {
                                                project<true, true>(li, lj, Et, buf, block);
                                                b = *std::max_element(block, block+nc);
                                        }
                                }
                                // Source norms include both density orientations.
                                // An output must allow for every primitive product
                                // accumulating into the same contracted AO entry.
                                pair->density = 2 * sym * d;
                                pair->bound = cached ? cached->bounds[pair-pairs] : b * max_cc * c2s_norm[li] * c2s_norm[lj] * iprim * jprim;
                                max_b = std::max(max_b, pair->bound);
                                sum_d += pair->density;
                                rho += Et_len;
                        } }
                }
                std::fill(jvec + rows[ish].loc, jvec + (rho - Et_dm), 0.);
                rows[ish].max_b = max_b;
                rows[ish].sum_d = sum_d;
        }
}

void jengine_dot_Et(double *vj, double *jvec,
                    MDRow *rows, int *ao_loc,
                    int *bas, int nbas, double *env, int nthreads)
{
        size_t nao = ao_loc[nbas];
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
        for (int ish = nbas-1; ish >= 0; --ish) {
                double Et[max_e], buf[hermite_count(2*jk::kMaxL)];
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
                                if (lij >= factorized_order) {
                                        project<true>(li, lj, Et, jvec_ij, block);
                                } else {
                                        for (int n = 0; n < nc; ++n) block[n] = 0.;
                                        for (int t = 0; t < Et_len; ++t)
                                        for (int n = 0; n < nc; ++n)
                                                block[n] += Et[t*nc+n] * jvec_ij[t];
                                }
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
