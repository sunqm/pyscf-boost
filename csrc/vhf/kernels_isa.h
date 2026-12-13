// ISA-specific kernel batch structs and function-pointer table declarations.
#pragma once

#include <immintrin.h>
#include <cstdint>
#include "jk_data.h"

namespace jk_avx2 {
struct PrimLaneBatch {
    __m256d p, q;
    __m256d h2p, h2q;
    __m256d pa_x, pa_y, pa_z;
    __m256d qc_x, qc_y, qc_z;
    __m256d pq_x, pq_y, pq_z;
    __m256d pref;  // Unscaled product before 1/sqrt(p+q)
};
struct PrimLaneBatchQ1 {
    PrimLaneBatch base;
    __m256d ab_x, ab_y, ab_z;
    __m256d cd_x, cd_y, cd_z;
};
using InitFn    = void (*)(const PrimLaneBatch& in, __m256d* __restrict__ acc);
using AccumFn   = void (*)(const PrimLaneBatch& in, __m256d* __restrict__ acc);
using EvalFn    = void (*)(const PrimLaneBatch& in, double* __restrict__ lane_out, int lane_stride);
using Q1Fn      = void (*)(const PrimLaneBatchQ1& in, double* __restrict__ lane_out, int lane_stride);
// SpAccumFn takes raw pref_s in in.pref and raw pref_p in pref_p (before /sqrt(p+q)).
using SpAccumFn = void (*)(const PrimLaneBatch& in, __m256d pref_p,
                           __m256d* __restrict__ acc_s, __m256d* __restrict__ acc_p);
struct ClassKernels {
    Q1Fn q1_fn;
    InitFn init_fn;
    AccumFn acc_fn;
    EvalFn ev_fn;
    bool q1_out_abcd; // true => q1_fn outputs (a,b,c,d) (1D-HRR fused), false => outputs [e,0|f,0]
};
extern const ClassKernels kKernels[55];
extern const SpAccumFn kSpAccumKernels[6];
} // namespace jk_avx2

namespace jk_avx512 {
struct PrimLaneBatch {
    __m512d p, q;
    __m512d h2p, h2q;
    __m512d pa_x, pa_y, pa_z;
    __m512d qc_x, qc_y, qc_z;
    __m512d pq_x, pq_y, pq_z;
    __m512d pref;  // Unscaled product before 1/sqrt(p+q)
};
struct PrimLaneBatchQ1 {
    PrimLaneBatch base;
    __m512d ab_x, ab_y, ab_z;
    __m512d cd_x, cd_y, cd_z;
};
using InitFn    = void (*)(const PrimLaneBatch& in, __m512d* __restrict__ acc);
using AccumFn   = void (*)(const PrimLaneBatch& in, __m512d* __restrict__ acc);
using EvalFn    = void (*)(const PrimLaneBatch& in, double* __restrict__ lane_out, int lane_stride);
using Q1Fn      = void (*)(const PrimLaneBatchQ1& in, double* __restrict__ lane_out, int lane_stride);
// SpAccumFn takes raw pref_s in in.pref and raw pref_p in pref_p (before /sqrt(p+q)).
using SpAccumFn = void (*)(const PrimLaneBatch& in, __m512d pref_p,
                           __m512d* __restrict__ acc_s, __m512d* __restrict__ acc_p);
struct ClassKernels {
    Q1Fn q1_fn;
    InitFn init_fn;
    AccumFn acc_fn;
    EvalFn ev_fn;
    bool q1_out_abcd; // true => q1_fn outputs (a,b,c,d) (1D-HRR fused), false => outputs [e,0|f,0]
};
extern const ClassKernels kKernels[55];
extern const SpAccumFn kSpAccumKernels[6];
} // namespace jk_avx512
