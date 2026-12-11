// Small ISA wrapper TUs for Stage A special-function ULP tests
#ifdef TEST_AVX512
#define JK_SIMD_WIDTH 8
#include "../special_simd.h"
using namespace jk_avx512;
#define SUFFIX avx512
#else
#define JK_SIMD_WIDTH 4
#include "../special_simd.h"
using namespace jk_avx2;
#define SUFFIX avx2
#endif

#define PASTE2(a, b) a##b
#define PASTE(a, b) PASTE2(a, b)

extern "C" void PASTE(eval_boys_, PASTE(SUFFIX, _test))(int max_m, const double* t_in, double* out) {
    Vec t = v_loadu(t_in);
    Vec res[13];
    switch (max_m) {
        case 0: eval_boys<0>(t, res); break;
        case 1: eval_boys<1>(t, res); break;
        case 2: eval_boys<2>(t, res); break;
        case 3: eval_boys<3>(t, res); break;
        case 4: eval_boys<4>(t, res); break;
        case 5: eval_boys<5>(t, res); break;
        case 6: eval_boys<6>(t, res); break;
        case 7: eval_boys<7>(t, res); break;
        case 8: eval_boys<8>(t, res); break;
        case 9: eval_boys<9>(t, res); break;
        case 10: eval_boys<10>(t, res); break;
        case 11: eval_boys<11>(t, res); break;
        default: eval_boys<12>(t, res); break;
    }
    for (int m = 0; m <= max_m; ++m) v_storeu(out + m * kSimdW, res[m]);
}

extern "C" void PASTE(eval_rys_, PASTE(SUFFIX, _test))(int N, const double* x_in, const double* ws_in,
                                                       double* r_out, double* w_out) {
    Vec x = v_loadu(x_in);
    Vec ws = v_loadu(ws_in);
    Vec r[13], w[13];
    switch (N) {
        case 1: eval_rys<1>(x, ws, r, w); break;
        case 2: eval_rys<2>(x, ws, r, w); break;
        case 3: eval_rys<3>(x, ws, r, w); break;
        case 4: eval_rys<4>(x, ws, r, w); break;
        case 5: eval_rys<5>(x, ws, r, w); break;
        case 6: eval_rys<6>(x, ws, r, w); break;
        case 7: eval_rys<7>(x, ws, r, w); break;
        case 8: eval_rys<8>(x, ws, r, w); break;
        case 9: eval_rys<9>(x, ws, r, w); break;
        case 10: eval_rys<10>(x, ws, r, w); break;
        case 11: eval_rys<11>(x, ws, r, w); break;
        case 12: eval_rys<12>(x, ws, r, w); break;
        case 13: eval_rys<13>(x, ws, r, w); break;
    }
    for (int k = 0; k < N; ++k) {
        v_storeu(r_out + k * kSimdW, r[k]);
        v_storeu(w_out + k * kSimdW, w[k]);
    }
}
