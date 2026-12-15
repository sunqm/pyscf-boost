#pragma once

#ifdef __AVX512F__
#define DFT_KERNEL(name) dft_avx512_##name
#else
#define DFT_KERNEL(name) dft_avx2_##name
#endif

// Native grid panel size and PySCF CINTcommon_fac_sp callback.
constexpr int DFT_PANEL_SIZE = 64;
using Factor = double (*)(int);
