#pragma once
#include <cstddef>

#ifdef __AVX512F__
#define DFT_KERNEL(name) dft_avx512_##name
#else
#define DFT_KERNEL(name) dft_avx2_##name
#endif

// Native grid panel size and PySCF CINTcommon_fac_sp callback.
constexpr int DFT_PANEL_SIZE = 64;
using Factor = double (*)(int);

// ABI of PySCF's grid_ao_drv.h and grid_ao_drv.c.
using Eval = void (*)(double*,double*,double*,double*,double*,double*,double*,
                      int,int,int,size_t,size_t,size_t);
using Spherical = double *(*)(double*,double*,int,int,int);

using LDA = void (*)(const void*,size_t,const double*,double*,double*);
using GGA = void (*)(const void*,size_t,const double*,const double*,double*,double*,double*);
using MGGA = void (*)(const void*,size_t,const double*,const double*,const double*,
                       const double*,double*,double*,double*,double*,double*);
