#include "dispatch.h"
#include <cmath>

// PBE (Phys. Rev. Lett. 77, 3865) with the modified PW92 uniform gas.
// xfrac is 1 for PBE and 3/4 for PBE0. Return low-density
// panels to LibXC. All inputs and outputs have LibXC's spin layout.
namespace {
constexpr double pi=3.14159265358979323846;
constexpr double beta=.06672455060314922, gamma=.031090690869654895;

struct Energy {
    double e, vrho, vsigma;
};

inline Energy exchange(double d, double g, double kf, double xfrac) {
    constexpr double kappa=.804, mu=.2195149727645171;
    double xs=.25/(kf*kf*d*d), s=g*xs;
    double ldx=-.75*xfrac*kf/pi;
    double f=kappa/(kappa+mu*s);
    double ex=ldx*(1+mu*s*f), dx=ldx*mu*f*f;
    return {ex, (4*ex-8*s*dx)/3, d*dx*xs};
}

struct Uniform {
    double e, dn; // energy and derivative with respect to log(d)
};

inline Uniform pw92(double rs, double r, double A, double alpha,
                    double b1, double b2, double b3, double b4) {
    double q=2*A*(b1*r+b2*rs+b3*r*rs+b4*rs*rs);
    double dq=2*A*(b1*r+2*b2*rs+3*b3*r*rs+4*b4*rs*rs);
    double l=std::log(1+1/q);
    return {-2*A*(1+alpha*rs)*l, A/3*(2*alpha*rs*l-(1+alpha*rs)*dq/(q*(1+q)))};
}

template<bool spin>
void evaluate(int n, double xfrac, const double *rho, const double *sigma, double *out) {
    double *v=out+n, *vs=v+(spin ? 2*n : n);
#pragma omp simd
    for (int i=0; i<n; ++i) {
        double d=spin ? rho[2*i]+rho[2*i+1] : rho[i];
        double g=spin ? sigma[3*i]+2*sigma[3*i+1]+sigma[3*i+2] : sigma[i];
        double root=std::exp(std::log(d)/3);
        double kf=3.093667726280136*root;
        double rs=.6203504908994001/root, r=std::sqrt(rs);
        Uniform pw=pw92(rs,r,.0310907,.21370,7.5957,3.5876,1.6382,.49294);
        double a=1, b=1, ca=1, cb=1, phi=1, dphi=0, dpz=0;
        if (spin) {
            // a and b are 1 +/- zeta. Interpolate the PW92 spin states.
            a=2*rho[2*i]/d;
            b=2*rho[2*i+1]/d;
            ca=std::exp(std::log(a)/3);
            cb=std::exp(std::log(b)/3);
            phi=.5*(ca*ca+cb*cb);
            dphi=(1/ca-1/cb)/3;
            double zeta=.5*(a-b);
            double z3=zeta*zeta*zeta, z4=z3*zeta;
            constexpr double c=.51984209978974638, fzz=1.7099209341613656;
            double f=(a*ca+b*cb-2)/c, df=4*(ca-cb)/(3*c);
            Uniform pol=pw92(rs,r,.01554535,.20548,14.1189,6.1977,3.3662,.62517);
            Uniform st=pw92(rs,r,.0168869,.11125,10.357,3.6231,.88026,.49671);
            double gap=pol.e-pw.e+st.e/fzz;
            double mix=z4*gap-st.e/fzz;
            dpz=df*mix+4*f*z3*gap;
            pw.e+=f*mix;
            pw.dn+=f*(z4*(pol.dn-pw.dn+st.dn/fzz)-st.dn/fzz);
        }
        // Differentiate H through t^2 and its dependence on the
        // uniform-gas energy and spin-scaling factor phi.
        double ts=pi/(16*kf*d*d*phi*phi), t=g*ts;
        double cube=phi*phi*phi;
        double h=1/(std::exp(-pw.e/(gamma*cube))-1);
        double u=beta/gamma*h*t, z=1/(1+u+u*u);
        double w=1+beta/gamma*t*(1+u)*z;
        double H=gamma*cube*std::log(w);
        double q=beta*z*z/w;
        double dt=cube*q*(1+2*u);
        double de=1-q*t*u*u*(2+u)*(1+h)/gamma;
        double ec=pw.e+H;
        double vc=ec+de*pw.dn-7./3*t*dt, sc=d*dt*ts;
        if (spin) {
            double vz=de*dpz+(3*H-2*t*dt-3*pw.e*(de-1))*dphi/phi;
            Energy x=exchange(2*rho[2*i],4*sigma[3*i],kf*ca,xfrac);
            Energy y=exchange(2*rho[2*i+1],4*sigma[3*i+2],kf*cb,xfrac);
            out[i]=.5*(a*x.e+b*y.e)+ec;
            v[2*i]=x.vrho+vc+b*vz;
            v[2*i+1]=y.vrho+vc-a*vz;
            vs[3*i]=2*x.vsigma+sc;
            vs[3*i+1]=2*sc;
            vs[3*i+2]=2*y.vsigma+sc;
        } else {
            Energy x=exchange(d,g,kf,xfrac);
            out[i]=x.e+ec;
            v[i]=x.vrho+vc;
            vs[i]=x.vsigma+sc;
        }
    }
}
}

extern "C" int DFT_KERNEL(pbe)(int n, double xfrac, const double *rho,
                                const double *sigma, double *out, int ns) {
    // LibXC applies density and sigma floors in the tail. Near full spin
    // polarization tiny differences in 1 +/- zeta amplify in d(phi)/dzeta.
    for (int i=0; i<n*ns; ++i)
        if (rho[i]<=1e-8) return 0;
    if (ns==1) {
        evaluate<false>(n,xfrac,rho,sigma,out);
    } else {
        for (int i=0; i<n; ++i) {
            double a=rho[2*i], b=rho[2*i+1];
            if (a<1e-4*b || b<1e-4*a) return 0;
        }
        evaluate<true>(n,xfrac,rho,sigma,out);
    }
    return 1;
}
