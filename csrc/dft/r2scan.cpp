#include "dispatch.h"
#include <algorithm>
#include <cmath>

// r²SCAN, Furness et al., J. Phys. Chem. Lett. 11, 8208 (2020),
// including the exchange and correlation gradient expansion corrections.
namespace {
constexpr double pi=3.14159265358979323846;
constexpr double eta=.001, dp=.361, gamma=.031090690869654895;

struct Switch {
    double f, df;
};

template<bool exchange>
inline Switch interpolate(double a) {
    constexpr double c1=exchange ? .667 : .64;
    constexpr double c2=exchange ? .8 : 1.5;
    constexpr double d=exchange ? 1.24 : .7;
    constexpr double c2p=exchange ? -.4445555 : -.4352;
    constexpr double c3p=exchange ? -.663086601049 : -1.535685604549;
    constexpr double c4p=exchange ? 1.451297044490 : 3.061560252175;
    constexpr double c5p=exchange ? -.887998041597 : -1.915710236206;
    constexpr double c6p=exchange ? .234528941479 : .516884468372;
    constexpr double c7p=exchange ? -.023185843322 : -.051848879792;
    double x=std::min(a,2.5);
    double p=1+x*(-c1+x*(c2p+x*(c3p+x*(c4p+x*(c5p+x*(c6p+x*c7p))))));
    double dp=-c1+x*(2*c2p+x*(3*c3p+x*(4*c4p+x*(5*c5p+x*(6*c6p+x*7*c7p)))));
    double r=1/(1-std::max(a,2.5));
    double f=-d*std::exp(c2*r);
    return {a>2.5 ? f : p, a>2.5 ? f*c2*r*r : dp};
}

// Value and first two derivatives in log(rs). The second derivative
// enters the gradient correction of the slowly varying limit.
struct Gas {
    double e, r, rr;
};

inline Gas pw92(double rs, double root, double A, double alpha,
                double b1, double b2, double b3, double b4) {
    double t1=b1*root, t2=b2*rs, t3=b3*root*rs, t4=b4*rs*rs;
    double q=2*A*(t1+t2+t3+t4);
    double dq=2*A*(.5*t1+t2+1.5*t3+2*t4);
    double ddq=2*A*(.25*t1+t2+2.25*t3+4*t4);
    double l=std::log(1+1/q), dl=-dq/(q*(1+q));
    double ddl=(1+2*q)*dl*dl-ddq/(q*(1+q));
    double u=alpha*rs;
    return {-2*A*(1+u)*l, -2*A*(u*l+(1+u)*dl), -2*A*(u*(l+2*dl)+(1+u)*ddl)};
}

struct Partial {
    double e, r, p, a, z; // energy and partials in log(rs), s², alpha, zeta
};

inline Partial exchange(double kf, double p, double a, double damp, double ddamp) {
    constexpr double k=.065, h0=1.174, mu=10./81;
    constexpr double c=(20./27+5*eta/3)*(h0-1)*(-.935300087551);
    double x=p*(mu+c*damp), f=k/(k+x);
    double h=1+x*f, dh=f*f*(mu+c*ddamp);
    double v=4.9479/std::sqrt(std::sqrt(std::max(p,1e-16)));
    double g=std::exp(-v);
    Switch mix=interpolate<true>(a);
    double ex=-.75*kf/pi, m=h+mix.f*(h0-h);
    double e=ex*m*(1-g);
    double dg=-.25*v*g/std::max(p,1e-16);
    return {e,-e,ex*((1-mix.f)*dh*(1-g)+m*dg),ex*(h0-h)*mix.df*(1-g),0};
}

// Spin factors and their derivatives with respect to zeta.
struct Polarization {
    double z, phi, dphi, D, dD, f, df, gc, dgc;
};

inline Polarization polarization(double a, double b, double ca, double cb) {
    constexpr double norm=.51984209978974638;
    double z=.5*(a-b);
    double f=(a*ca+b*cb-2)/norm, df=4*(ca-cb)/(3*norm);
    double z2=z*z, z4=z2*z2, z11=z4*z4*z2*z;
    constexpr double c=2.363*norm/2;
    return {z, .5*(ca*ca+cb*cb), (1/ca-1/cb)/3,
            .5*(a*ca*ca+b*cb*cb), 5./6*(ca*ca-cb*cb), f, df,
            (1-c*f)*(1-z*z11), -c*df*(1-z*z11)-12*z11*(1-c*f)};
}

template<bool spin>
inline Partial correlation(double kf, double rs, double p, double a, double damp,
                           double ddamp, Polarization s) {
    constexpr double b=.0285764, chi=.12802585262625815;
    double root=std::sqrt(rs);
    double den=1+.0889*root+.125541*rs;
    double dr=(.5*.0889*root+.125541*rs)/den;
    double ddr=(.25*.0889*root+.125541*rs)/den;
    Gas iso={-b/den,b/den*dr,-b/den*(2*dr*dr-ddr)};
    Gas pw=pw92(rs,root,.0310907,.21370,7.5957,3.5876,1.6382,.49294);
    double pz=0, prz=0;
    if (spin) {
        Gas pol=pw92(rs,root,.01554535,.20548,14.1189,6.1977,3.3662,.62517);
        Gas st=pw92(rs,root,.0168869,.11125,10.357,3.6231,.88026,.49671);
        constexpr double fzz=1.7099209341613656;
        double z3=s.z*s.z*s.z, z4=z3*s.z;
        double gap=pol.e-pw.e+st.e/fzz, gr=pol.r-pw.r+st.r/fzz;
        double mix=z4*gap-st.e/fzz, mr=z4*gr-st.r/fzz;
        pz=s.df*mix+4*s.f*z3*gap;
        prz=s.df*mr+4*s.f*z3*gr;
        pw.e+=s.f*mix;
        pw.r+=s.f*mr;
        pw.rr+=s.f*(z4*(pol.rr-pw.rr+st.rr/fzz)-st.rr/fzz);
    }
    double w0=std::exp(-iso.e/b)-1;
    double g0=1/std::sqrt(std::sqrt(1+4*chi*p)), l0=1+w0*(1-g0);
    double unpol=iso.e+b*std::log(l0);
    double e0=s.gc*unpol, r0=s.gc*g0/l0*iso.r;
    double p0=s.gc*b*w0*g0*chi/((1+4*chi*p)*l0);

    // The gradient correction in Eq. S34 involves both the energy
    // difference between the two LSDA limits and its radial derivative.
    double cube=s.phi*s.phi*s.phi, K=gamma*cube;
    double w=std::exp(-pw.e/K)-1;
    double beta=.06672455060314922*(1+.1*rs)/(1+.1778*rs);
    double slope=beta*pi*kf/(4*s.phi*s.phi);
    double ds=slope*(.1*rs/(1+.1*rs)-.1778*rs/(1+.1778*rs)-1);
    double c=-.711402334289/(27*s.D*cube);
    double corr=c*(20*(s.gc*iso.r-pw.r)-45*eta*(s.gc*iso.e-pw.e));
    double dc=c*(20*(s.gc*iso.rr-pw.rr)-45*eta*(s.gc*iso.r-pw.r));
    double y=p*(slope-corr*damp)/(gamma*w);
    double yr=p*(ds-dc*damp)/(gamma*w)+y*(1+w)*pw.r/(K*w);
    double yp=(slope-corr*ddamp)/(gamma*w);
    double g=1/std::sqrt(std::sqrt(1+4*y)), l=1+w*(1-g);
    double e1=pw.e+K*std::log(l);
    double ey=K*w*g/((1+4*y)*l);
    double r1=g/l*pw.r+ey*yr, p1=ey*yp;
    Switch mix=interpolate<false>(a);
    double ez=0;
    if (spin) {
        double h=s.dphi/s.phi;
        double cz=c*(20*(s.dgc*iso.r-prz)-45*eta*(s.dgc*iso.e-pz))
                 -corr*(s.dD/s.D+3*h);
        double yz=p*(-2*h*slope-cz*damp)/(gamma*w)+y*(1+w)*(pz-3*h*pw.e)/(K*w);
        double z1=g/l*(pz-3*h*pw.e)+3*h*e1+ey*yz;
        ez=z1+mix.f*(s.dgc*unpol-z1);
    }
    return {e1+mix.f*(e0-e1), r1+mix.f*(r0-r1), p1+mix.f*(p0-p1), mix.df*(e0-e1), ez};
}

struct Result {
    double e, v, vs, vt, vz;
};

// Transform from partials of epsilon to derivatives of rho*epsilon.
template<bool spin, bool with_exchange, bool with_correlation>
inline Result evaluate(double d, double sigma, double tau, double kf, Polarization s) {
    double tw=sigma/(8*d), tu=.3*kf*kf*d*s.D, den=tu+eta*tw;
    double a=(tau-tw)/den;
    double ds=.25/(kf*kf*d*d), p=sigma*ds;
    double t=p*p/(dp*dp*dp*dp);
    double damp=std::exp(-t), ddamp=damp*(1-2*t);
    Partial x={}, c={};
    if (with_exchange) x=exchange(kf,p,a,damp,ddamp);
    if (with_correlation) {
        double rs=1.9191582926775128/kf;
        c=correlation<spin>(kf,rs,p,a,damp,ddamp,s);
    }
    double e=x.e+c.e, ep=x.p+c.p, ea=(x.a+c.a)/den;
    return {e, e-(x.r+c.r+8*p*ep)/3+ea*(tw*(1+eta*a)-5./3*a*tu),
            d*ep*ds-ea*(1+eta*a)/8, d*ea, c.z-ea*a*tu*s.dD/s.D};
}
}

extern "C" int DFT_KERNEL(r2scan)(int n, const double *rho, const double *sigma,
                                   const double *tau, double *out, int ns) {
    // Retain LibXC in the tails, near full polarization and below tau_W.
    for (int i=0; i<n*ns; ++i) {
        int j=ns==1 ? i : 3*(i/2)+2*(i%2);
        if (rho[i]<1e-7 || tau[i]<1e-14 || 8*rho[i]*tau[i]<sigma[j]) return 0;
    }
    constexpr Polarization unpolarized={0,1,0,1,0,0,0,1,0};
    double *v=out+n, *vs=v+ns*n, *vt=vs+(ns==1 ? n : 3*n);
    if (ns==1) {
#pragma omp simd
        for (int i=0; i<n; ++i) {
            double d=rho[i], kf=3.093667726280136*std::exp(std::log(d)/3);
            Result r=evaluate<false,true,true>(d,sigma[i],tau[i],kf,unpolarized);
            out[i]=r.e;
            v[i]=r.v;
            vs[i]=r.vs;
            vt[i]=r.vt;
        }
        return 1;
    }
    for (int i=0; i<n; ++i) {
        double a=rho[2*i], b=rho[2*i+1];
        if (a<1e-4*b || b<1e-4*a) return 0;
    }
#pragma omp simd
    for (int i=0; i<n; ++i) {
        double d=rho[2*i]+rho[2*i+1], kf=3.093667726280136*std::exp(std::log(d)/3);
        double a=2*rho[2*i]/d, b=2*rho[2*i+1]/d;
        double ca=std::exp(std::log(a)/3), cb=std::exp(std::log(b)/3);
        double g=sigma[3*i]+2*sigma[3*i+1]+sigma[3*i+2];
        Result c=evaluate<true,false,true>(d,g,tau[2*i]+tau[2*i+1],kf,polarization(a,b,ca,cb));
        Result x=evaluate<false,true,false>(2*rho[2*i],4*sigma[3*i],2*tau[2*i],kf*ca,unpolarized);
        Result y=evaluate<false,true,false>(2*rho[2*i+1],4*sigma[3*i+2],2*tau[2*i+1],kf*cb,unpolarized);
        out[i]=.5*(a*x.e+b*y.e)+c.e;
        v[2*i]=x.v+c.v+b*c.vz;
        v[2*i+1]=y.v+c.v-a*c.vz;
        vs[3*i]=2*x.vs+c.vs;
        vs[3*i+1]=2*c.vs;
        vs[3*i+2]=2*y.vs+c.vs;
        vt[2*i]=x.vt+c.vt;
        vt[2*i+1]=y.vt+c.vt;
    }
    return 1;
}
