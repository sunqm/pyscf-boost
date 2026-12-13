#include <float.h>
#include <math.h>
#include "simd.h"
#include "vhf.h"

#define LSUM_MAX        (LMAX*4)
#define SML_FLOAT64     (DBL_EPSILON * .5)
#define SQRTPIE4        .8862269254527580136490837416705725913987747280611935641069038949264
/*
 * Relative errors of fmt1_erfc_like are of
 *      (2*t)**(m-1) / (2m-3)!! * machine_precision * fmt_val
 * Errors of the other choice are
 *      (2m-1)!! / (2*t)**(m-1) * machine_precision * fmt_val
 * Given m, the turn-over point for t should satisfy
 *      (2m-1)!! / (2*t)**(m-1) > (2m-1)**.5
 * t0 = .5 * ((2m-1)!!/(2m-1)**.5)**(1/(m-1))
 */
static double TURNOVER_POINT[] = {
        0.,
        0.5,  // Avoid cancellation in F1 for nearly coincident centers.
        0.866025403784,
        1.295010032056,
        1.705493613097,
        2.106432965305,
        2.501471934009,
        2.892473348218,
        3.280525047072,
        3.666320693281,
        4.05033123037 ,
        4.432891808508,
        4.814249856864,
        5.194593501454,
        5.574069276051,
        5.952793645111,
        6.330860773135,
        6.708347923415,
        7.08531930745 ,
        7.461828891625,
        7.837922483937,
        8.213639312398,
        8.589013237349,
        8.964073695432,
        9.338846443746,
        9.713354153046,
        10.08761688545,
        10.46165248270,
        10.83547688448,
        11.20910439128,
        11.58254788331,
        11.95581900374,
        12.32892831326,
        12.70188542111,
        13.07469909673,
        13.44737736550,
        13.81992759110,
        14.19235654675,
        14.56467047710,
        14.93687515212
};

static void fmt_downward(double *f, double t, int m)
{
        int i;
        double b = m + 0.5;
        double bi = b;
        double e = .5 * exp(-t);
        double x = e;
        double s = e;
        double tol = SML_FLOAT64 * e;
        while (x > tol) {
                bi += 1.;
                x *= t / bi;
                s += x;
        }
        double fval = s / b;
        f[m] = fval;
        for (i = m-1; i >= 0; i--) {
                b -= 1.;
                fval = (e + t * fval) / b;
                f[i] = fval;
        }
}

void gamma_inc_like(double *f, double t, int m)
{
        if (t == 0) {
                int i;
                f[0] = 1.;
                for (i = 1; i <= m; i++) {
                        f[i] = 1./(2*i+1);
                }
        } else if (t < TURNOVER_POINT[m]) {
                // assert (t < 700)
                fmt_downward(f, t, m);
        } else {
                int i;
                double tt = sqrt(t);
                double fval = SQRTPIE4 / tt * erf(tt);
                f[0] = fval;
                if (m > 0) {
                        double e = .5 * exp(-t);
                        double b = 1. / t;
                        double b1 = .5;
                        for (i = 1; i <= m; i++) {
                                fval = b * (b1 * fval - e);
                                f[i] = fval;
                                b1 += 1.;
                        }
                }
        }
}

void eval_boys(double *boys, int l, double a, double fac, double *rpq)
{
        double rx = rpq[0];
        double ry = rpq[1];
        double rz = rpq[2];
        double r2 = rx*rx + ry*ry + rz*rz;
        double a2 = -2. * a;
        gamma_inc_like(boys, a*r2, l);
        boys[0] *= fac;
        for (int i = 1; i <= l; i++) {
                fac *= a2;
                boys[i] *= fac;
        }
}

#ifdef SIMDD
static __MD _mm_expn(__MD t)
{
        __MD e = -t;
        double *_e = (double *)&e;
        for (int i = 0; i < SIMDD; i++) {
                _e[i] = exp(_e[i]);
        }
        return e;
}

static void gamma_inc_like_simd(__MD *f, __MD t, int m)
{
        if (MM_CMP(t, MM_SET1(TURNOVER_POINT[m]), _CMP_LE_OQ) == 0) {
                __MD tt = MM_SQRT(t);
                __MD erf_tt = tt;
                double *_erf_tt = (double *)&erf_tt;
                for (int k = 0; k < SIMDD; k++) {
                        _erf_tt[k] = erf(_erf_tt[k]);
                }
                __MD fval = MM_SET1(SQRTPIE4) / tt * erf_tt;
                f[0] = fval;
                if (m > 0) {
                        __MD c1 = MM_SET1(1.);
                        __MD i5 = MM_SET1(.5);
                        __MD e = i5 * _mm_expn(t); // exp(-t)
                        __MD b = c1 / t;
                        for (int i = 1; i <= m; i++) {
                                fval = b * (i5 * fval - e);
                                f[i] = fval;
                                i5 += c1;
                        }
                }
        } else {
                double *_t = (double *)&t;
                double *_f = (double *)f;
                double tmp[(LSUM_MAX+1)];
                for (int k = 0; k < SIMDD; k++) {
                        gamma_inc_like(tmp, _t[k], m);
                        for (int i = 0; i <= m; i++) {
                                _f[i*SIMDD+k] = tmp[i];
                        }
                }
        }
}

void eval_boys_simd(__MD *boys, int l, __MD a, __MD fac, __MD *rpq)
{
        __MD rx = rpq[0];
        __MD ry = rpq[1];
        __MD rz = rpq[2];
        __MD r2 = rx*rx + ry*ry + rz*rz;
        __MD a2 = -2. * a;
        gamma_inc_like_simd(boys, a*r2, l);
        boys[0] *= fac;
        for (int i = 1; i <= l; i++) {
                fac *= a2;
                boys[i] *= fac;
        }
}
#endif
