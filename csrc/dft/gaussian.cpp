#include "dispatch.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// exp(-x) for x = alpha*r^2 >= 0. Reduce to |r| <= log(2)/2 with
// split log(2), then use Estrin's scheme to keep the FMAs independent.
static inline double radial(double x) {
    x=std::min(x,709.);
    double k=std::floor(x*1.4426950408889634+.5);
    double r=std::fma(k,0.6931471805582987,-x);
    r=std::fma(k,1.6465949582897082e-12,r);
    double r2=r*r, r4=r2*r2;
    double p2=.5+r/6;
    double p4=1./24+r/120;
    double p6=1./720+r/5040;
    double p8=1./40320+r/362880;
    double p10=1./3628800+r*(1./39916800+r/479001600);
    double p=(p2+r2*p4)+r4*(p6+r2*p8)+r4*r4*p10;
    // k = 1023 gives zero in the negligible subnormal tail.
    uint64_t bits=uint64_t(1023-int(k))<<52;
    double scale;
    std::memcpy(&scale,&bits,sizeof(scale));
    return scale*(1+(r+r2*p));
}

// Contract radial factors and twice their derivatives with respect to r^2.
// libcgto pads each row to 56, the direct panel uses the entire row.
template<int B, int stride>
static void contract_radial(double *out, const double *rr, const double *alpha,
                            const double *coeff, int np, int nc, double factor) {
    double *deriv=out+40*stride;
    double prim[B];
    // At alpha*r^2 > 128 the radial factor is below 3e-56. Leave
    // ample headroom for angular powers and first derivatives.
    double min_rr=*std::min_element(rr,rr+B);
    bool first=true;
    for (int i=0; i<np; ++i) {
        if (alpha[i]*min_rr>128) continue;
#pragma omp simd
        for (int k=0; k<B; ++k)
            prim[k]=factor*radial(alpha[i]*rr[k]);
        for (int j=0; j<nc; ++j) {
            double c=coeff[j*np+i], d=-2*alpha[i]*c;
#pragma omp simd
            for (int k=0; k<B; ++k) {
                int h=j*stride+k;
                out[h]=(first ? 0. : out[h])+c*prim[k];
                deriv[h]=(first ? 0. : deriv[h])+d*prim[k];
            }
        }
        first=false;
    }
    if (first) {
        std::fill_n(out,nc*stride,0.);
        std::fill_n(deriv,nc*stride,0.);
    }
}

extern "C" int DFT_KERNEL(gaussian)(double *out, double *xyz, double *alpha, double *coeff,
                        int, int np, int nc, size_t, double factor) {
    constexpr int B=32, stride=56;
    double rr[B];
    for (int k=0; k<B; ++k)
        rr[k]=xyz[k]*xyz[k]+xyz[stride+k]*xyz[stride+k]+xyz[2*stride+k]*xyz[2*stride+k];
    contract_radial<B,stride>(out,rr,alpha,coeff,np,nc,factor);
    return 1;
}

namespace {
constexpr int B=64;

// Real solid harmonics in libcint order. Apply the product rule to the
// polynomial and the radial contraction once per AO and grid point.
template<int L, bool single>
inline void harmonics(double *out, int pitch, int stride, const double *xyz, const double *prim,
                      double alpha, double coeff) {
#pragma omp simd
    for (int g=0; g<B; ++g) {
        double x=xyz[g], y=xyz[B+g], z=xyz[2*B+g];
        double e=single ? coeff*radial(alpha*xyz[3*B+g]) : prim[g];
        double d=single ? -2*alpha*e : prim[40*B+g];
        double dx=d*x, dy=d*y, dz=d*z;
        auto put = [&](int i, double c, double p, double px, double py, double pz) {
            double *dst=out+i*pitch+g;
            dst[0]=c*e*p;
            dst[stride]=c*(dx*p+e*px);
            dst[2*stride]=c*(dy*p+e*py);
            dst[3*stride]=c*(dz*p+e*pz);
        };
        double xx=x*x, yy=y*y, zz=z*z, xy=x*y, yz=y*z, xz=x*z;
        double r=xx+yy, q=xx-yy;
        if constexpr (L==0) {
            put(0,1,1,0,0,0);
        } else if constexpr (L==1) {
            put(0,1,x,1,0,0);
            put(1,1,y,0,1,0);
            put(2,1,z,0,0,1);
        } else if constexpr (L==2) {
            constexpr double a=1.0925484305920792, b=.31539156525252;
            put(0,a,xy,y,x,0);
            put(1,a,yz,0,z,y);
            put(2,b,2*zz-r,-2*x,-2*y,4*z);
            put(3,a,xz,z,0,x);
            put(4,a*.5,q,2*x,-2*y,0);
        } else if constexpr (L==3) {
            constexpr double a=.59004358992664352, b=2.8906114426405543;
            constexpr double c=.45704579946446572, h=.37317633259011540;
            double u=4*zz-r;
            put(0,a,y*(3*xx-yy),6*xy,3*q,0);
            put(1,b,xy*z,yz,xz,xy);
            put(2,c,y*u,-2*xy,u-2*yy,8*yz);
            put(3,h,z*(2*zz-3*r),-6*xz,-6*yz,6*zz-3*r);
            put(4,c,x*u,u-2*xx,-2*xy,8*xz);
            put(5,b*.5,z*q,2*xz,-2*yz,q);
            put(6,a,x*(xx-3*yy),3*q,-6*xy,0);
        } else {
            constexpr double a=2.5033429417967046, b=1.7701307697799304;
            constexpr double c=.94617469575755997, h=.66904654355728921;
            constexpr double j=.10578554691520431;
            double u=6*zz-r, v=4*zz-3*r, w=4*zz-r, xyz3=xy*z;
            double s=3*xx-yy, t=xx-3*yy;
            put(0,a,xy*q,y*s,x*t,0);
            put(1,b,yz*s,6*xyz3,3*z*q,y*s);
            put(2,c,xy*u,y*(u-2*xx),x*(u-2*yy),12*xyz3);
            put(3,h,yz*v,-6*xyz3,z*(v-6*yy),3*y*w);
            put(4,j,8*zz*zz-24*r*zz+3*r*r,12*x*(r-4*zz),12*y*(r-4*zz),16*z*(2*zz-3*r));
            put(5,h,xz*v,z*(v-6*xx),-6*xyz3,3*x*w);
            put(6,c*.5,q*u,4*x*(3*zz-xx),-4*y*(3*zz-yy),12*z*q);
            put(7,b,xz*t,3*z*q,-6*xyz3,x*t);
            put(8,a*.25,q*q-4*xy*xy,4*x*t,-4*y*s,0);
        }
    }
}

template<int L>
void shell(double *out, int pitch, int stride, const double *xyz, const double *alpha,
           const double *coeff, int np, int nc, double factor, double *prim) {
    if (np==1 && nc==1) {
        harmonics<L,true>(out,pitch,stride,xyz,nullptr,alpha[0],coeff[0]*factor);
    } else {
        contract_radial<B,B>(prim,xyz+3*B,alpha,coeff,np,nc,factor);
        for (int j=0; j<nc; ++j)
            harmonics<L,false>(out+j*(2*L+1)*pitch,pitch,stride,xyz,prim+j*B,0.,0.);
    }
}
} // namespace

extern "C" void DFT_KERNEL(spherical)(double *out, int pitch, int stride, int l, const double *xyz,
                  const double *alpha, const double *coeff, int np, int nc, double factor,
                  double *prim) {
    static constexpr decltype(&shell<0>) funcs[]={shell<0>,shell<1>,shell<2>,shell<3>,shell<4>};
    funcs[l](out,pitch,stride,xyz,alpha,coeff,np,nc,factor,prim);
}
