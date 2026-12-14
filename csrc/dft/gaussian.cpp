#include "dispatch.h"
#include <cmath>
#include <cstddef>

// libcgto GTOcontract_exp1 layout for a full 56-point panel. Vectorize
// across points even for multiply contracted shells.
extern "C" int DFT_KERNEL(gaussian)(double *out, double *xyz, double *alpha, double *coeff,
                        int, int np, int nc, size_t, double factor) {
    constexpr int B=56;
    double *deriv=out+40*B; // NPRIMAX in grid_ao_drv.h
    double rr[B], prim[B];
    for (int k=0; k<B; ++k)
        rr[k]=xyz[k]*xyz[k]+xyz[B+k]*xyz[B+k]+xyz[2*B+k]*xyz[2*B+k];
    for (int i=0; i<np; ++i) {
#pragma omp simd
        for (int k=0; k<B; ++k)
            prim[k]=factor*std::exp(-alpha[i]*rr[k]);
        for (int j=0; j<nc; ++j) {
            double c=coeff[j*np+i], d=-2*alpha[i]*c;
#pragma omp simd
            for (int k=0; k<B; ++k) {
                int h=j*B+k;
                out[h]=(i ? out[h] : 0.)+c*prim[k];
                deriv[h]=(i ? deriv[h] : 0.)+d*prim[k];
            }
        }
    }
    return 1;
}
