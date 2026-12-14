#pragma once

#ifdef __AVX512F__
#define DFT_KERNEL(name) dft_avx512_##name
#else
#define DFT_KERNEL(name) dft_avx2_##name
#endif
