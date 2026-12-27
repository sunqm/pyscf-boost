#pragma once

#include "md_simd.h"

namespace MD_SIMD {

// Shared unrolled R recurrences for fixed and general MD kernels.
template<class V>
static inline __attribute__((always_inline)) void iter_Rt_1_simd(V *out, V *Rt, V rx, V ry, V rz)
{
        out[1] = rz * Rt[0];
        out[2] = ry * Rt[0];
        out[3] = rx * Rt[0];
}

template<class V>
static inline __attribute__((always_inline)) void iter_Rt_2_simd(V *out, V *Rt, V rx, V ry, V rz)
{
        out[1] = rz * Rt[0];
        out[2] = rz * Rt[1] + Rt[0];
        out[3] = ry * Rt[0];
        out[4] = ry * Rt[1];
        out[5] = ry * Rt[2] + Rt[0];
        out[6] = rx * Rt[0];
        out[7] = rx * Rt[1];
        out[8] = rx * Rt[2];
        out[9] = rx * Rt[3] + Rt[0];
}

template<class V>
static inline __attribute__((always_inline)) void iter_Rt_3_simd(V *out, V *Rt, V rx, V ry, V rz)
{
        out[1] = rz * Rt[0];
        out[2] = rz * Rt[1] + Rt[0];
        out[3] = rz * Rt[2] + 2 * Rt[1];
        out[4] = ry * Rt[0];
        out[5] = ry * Rt[1];
        out[6] = ry * Rt[2];
        out[7] = ry * Rt[3] + Rt[0];
        out[8] = ry * Rt[4] + Rt[1];
        out[9] = ry * Rt[5] + 2 * Rt[3];
        out[10] = rx * Rt[0];
        out[11] = rx * Rt[1];
        out[12] = rx * Rt[2];
        out[13] = rx * Rt[3];
        out[14] = rx * Rt[4];
        out[15] = rx * Rt[5];
        out[16] = rx * Rt[6] + Rt[0];
        out[17] = rx * Rt[7] + Rt[1];
        out[18] = rx * Rt[8] + Rt[3];
        out[19] = rx * Rt[9] + 2 * Rt[6];
}

static inline __attribute__((always_inline)) void iter_Rt_4_simd(Vec *out, Vec *Rt, Vec rx, Vec ry, Vec rz)
{
        out[1] = rz * Rt[0];
        out[2] = rz * Rt[1] + Rt[0];
        out[3] = rz * Rt[2] + 2 * Rt[1];
        out[4] = rz * Rt[3] + 3 * Rt[2];
        out[5] = ry * Rt[0];
        out[6] = ry * Rt[1];
        out[7] = ry * Rt[2];
        out[8] = ry * Rt[3];
        out[9] = ry * Rt[4] + Rt[0];
        out[10] = ry * Rt[5] + Rt[1];
        out[11] = ry * Rt[6] + Rt[2];
        out[12] = ry * Rt[7] + 2 * Rt[4];
        out[13] = ry * Rt[8] + 2 * Rt[5];
        out[14] = ry * Rt[9] + 3 * Rt[7];
        out[15] = rx * Rt[0];
        out[16] = rx * Rt[1];
        out[17] = rx * Rt[2];
        out[18] = rx * Rt[3];
        out[19] = rx * Rt[4];
        out[20] = rx * Rt[5];
        out[21] = rx * Rt[6];
        out[22] = rx * Rt[7];
        out[23] = rx * Rt[8];
        out[24] = rx * Rt[9];
        out[25] = rx * Rt[10] + Rt[0];
        out[26] = rx * Rt[11] + Rt[1];
        out[27] = rx * Rt[12] + Rt[2];
        out[28] = rx * Rt[13] + Rt[4];
        out[29] = rx * Rt[14] + Rt[5];
        out[30] = rx * Rt[15] + Rt[7];
        out[31] = rx * Rt[16] + 2 * Rt[10];
        out[32] = rx * Rt[17] + 2 * Rt[11];
        out[33] = rx * Rt[18] + 2 * Rt[13];
        out[34] = rx * Rt[19] + 3 * Rt[16];
}

static inline __attribute__((always_inline)) void iter_Rt_5_simd(Vec *out, Vec *Rt, Vec rx, Vec ry, Vec rz)
{
        out[1] = rz * Rt[0];
        out[2] = rz * Rt[1] + Rt[0];
        out[3] = rz * Rt[2] + 2 * Rt[1];
        out[4] = rz * Rt[3] + 3 * Rt[2];
        out[5] = rz * Rt[4] + 4 * Rt[3];
        out[6] = ry * Rt[0];
        out[7] = ry * Rt[1];
        out[8] = ry * Rt[2];
        out[9] = ry * Rt[3];
        out[10] = ry * Rt[4];
        out[11] = ry * Rt[5] + Rt[0];
        out[12] = ry * Rt[6] + Rt[1];
        out[13] = ry * Rt[7] + Rt[2];
        out[14] = ry * Rt[8] + Rt[3];
        out[15] = ry * Rt[9] + 2 * Rt[5];
        out[16] = ry * Rt[10] + 2 * Rt[6];
        out[17] = ry * Rt[11] + 2 * Rt[7];
        out[18] = ry * Rt[12] + 3 * Rt[9];
        out[19] = ry * Rt[13] + 3 * Rt[10];
        out[20] = ry * Rt[14] + 4 * Rt[12];
        out[21] = rx * Rt[0];
        out[22] = rx * Rt[1];
        out[23] = rx * Rt[2];
        out[24] = rx * Rt[3];
        out[25] = rx * Rt[4];
        out[26] = rx * Rt[5];
        out[27] = rx * Rt[6];
        out[28] = rx * Rt[7];
        out[29] = rx * Rt[8];
        out[30] = rx * Rt[9];
        out[31] = rx * Rt[10];
        out[32] = rx * Rt[11];
        out[33] = rx * Rt[12];
        out[34] = rx * Rt[13];
        out[35] = rx * Rt[14];
        out[36] = rx * Rt[15] + Rt[0];
        out[37] = rx * Rt[16] + Rt[1];
        out[38] = rx * Rt[17] + Rt[2];
        out[39] = rx * Rt[18] + Rt[3];
        out[40] = rx * Rt[19] + Rt[5];
        out[41] = rx * Rt[20] + Rt[6];
        out[42] = rx * Rt[21] + Rt[7];
        out[43] = rx * Rt[22] + Rt[9];
        out[44] = rx * Rt[23] + Rt[10];
        out[45] = rx * Rt[24] + Rt[12];
        out[46] = rx * Rt[25] + 2 * Rt[15];
        out[47] = rx * Rt[26] + 2 * Rt[16];
        out[48] = rx * Rt[27] + 2 * Rt[17];
        out[49] = rx * Rt[28] + 2 * Rt[19];
        out[50] = rx * Rt[29] + 2 * Rt[20];
        out[51] = rx * Rt[30] + 2 * Rt[22];
        out[52] = rx * Rt[31] + 3 * Rt[25];
        out[53] = rx * Rt[32] + 3 * Rt[26];
        out[54] = rx * Rt[33] + 3 * Rt[28];
        out[55] = rx * Rt[34] + 4 * Rt[31];
}

static inline __attribute__((always_inline)) void iter_Rt_6_simd(Vec *out, Vec *Rt, Vec rx, Vec ry, Vec rz)
{
        out[1] = rz * Rt[0];
        out[2] = rz * Rt[1] + Rt[0];
        out[3] = rz * Rt[2] + 2 * Rt[1];
        out[4] = rz * Rt[3] + 3 * Rt[2];
        out[5] = rz * Rt[4] + 4 * Rt[3];
        out[6] = rz * Rt[5] + 5 * Rt[4];
        out[7] = ry * Rt[0];
        out[8] = ry * Rt[1];
        out[9] = ry * Rt[2];
        out[10] = ry * Rt[3];
        out[11] = ry * Rt[4];
        out[12] = ry * Rt[5];
        out[13] = ry * Rt[6] + Rt[0];
        out[14] = ry * Rt[7] + Rt[1];
        out[15] = ry * Rt[8] + Rt[2];
        out[16] = ry * Rt[9] + Rt[3];
        out[17] = ry * Rt[10] + Rt[4];
        out[18] = ry * Rt[11] + 2 * Rt[6];
        out[19] = ry * Rt[12] + 2 * Rt[7];
        out[20] = ry * Rt[13] + 2 * Rt[8];
        out[21] = ry * Rt[14] + 2 * Rt[9];
        out[22] = ry * Rt[15] + 3 * Rt[11];
        out[23] = ry * Rt[16] + 3 * Rt[12];
        out[24] = ry * Rt[17] + 3 * Rt[13];
        out[25] = ry * Rt[18] + 4 * Rt[15];
        out[26] = ry * Rt[19] + 4 * Rt[16];
        out[27] = ry * Rt[20] + 5 * Rt[18];
        out[28] = rx * Rt[0];
        out[29] = rx * Rt[1];
        out[30] = rx * Rt[2];
        out[31] = rx * Rt[3];
        out[32] = rx * Rt[4];
        out[33] = rx * Rt[5];
        out[34] = rx * Rt[6];
        out[35] = rx * Rt[7];
        out[36] = rx * Rt[8];
        out[37] = rx * Rt[9];
        out[38] = rx * Rt[10];
        out[39] = rx * Rt[11];
        out[40] = rx * Rt[12];
        out[41] = rx * Rt[13];
        out[42] = rx * Rt[14];
        out[43] = rx * Rt[15];
        out[44] = rx * Rt[16];
        out[45] = rx * Rt[17];
        out[46] = rx * Rt[18];
        out[47] = rx * Rt[19];
        out[48] = rx * Rt[20];
        out[49] = rx * Rt[21] + Rt[0];
        out[50] = rx * Rt[22] + Rt[1];
        out[51] = rx * Rt[23] + Rt[2];
        out[52] = rx * Rt[24] + Rt[3];
        out[53] = rx * Rt[25] + Rt[4];
        out[54] = rx * Rt[26] + Rt[6];
        out[55] = rx * Rt[27] + Rt[7];
        out[56] = rx * Rt[28] + Rt[8];
        out[57] = rx * Rt[29] + Rt[9];
        out[58] = rx * Rt[30] + Rt[11];
        out[59] = rx * Rt[31] + Rt[12];
        out[60] = rx * Rt[32] + Rt[13];
        out[61] = rx * Rt[33] + Rt[15];
        out[62] = rx * Rt[34] + Rt[16];
        out[63] = rx * Rt[35] + Rt[18];
        out[64] = rx * Rt[36] + 2 * Rt[21];
        out[65] = rx * Rt[37] + 2 * Rt[22];
        out[66] = rx * Rt[38] + 2 * Rt[23];
        out[67] = rx * Rt[39] + 2 * Rt[24];
        out[68] = rx * Rt[40] + 2 * Rt[26];
        out[69] = rx * Rt[41] + 2 * Rt[27];
        out[70] = rx * Rt[42] + 2 * Rt[28];
        out[71] = rx * Rt[43] + 2 * Rt[30];
        out[72] = rx * Rt[44] + 2 * Rt[31];
        out[73] = rx * Rt[45] + 2 * Rt[33];
        out[74] = rx * Rt[46] + 3 * Rt[36];
        out[75] = rx * Rt[47] + 3 * Rt[37];
        out[76] = rx * Rt[48] + 3 * Rt[38];
        out[77] = rx * Rt[49] + 3 * Rt[40];
        out[78] = rx * Rt[50] + 3 * Rt[41];
        out[79] = rx * Rt[51] + 3 * Rt[43];
        out[80] = rx * Rt[52] + 4 * Rt[46];
        out[81] = rx * Rt[53] + 4 * Rt[47];
        out[82] = rx * Rt[54] + 4 * Rt[49];
        out[83] = rx * Rt[55] + 5 * Rt[52];
}

template<int L, class V>
static inline __attribute__((always_inline)) void recurrence(V *rt, V *boys, V *pq)
{
        rt[0] = boys[0];
        if constexpr (L > 0) {
                V prev[hermite_count(L-1)];
                recurrence<L-1>(prev, boys+1, pq);
                if constexpr (L == 1) iter_Rt_1_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 2) iter_Rt_2_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 3) iter_Rt_3_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 4) iter_Rt_4_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 5) iter_Rt_5_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 6) iter_Rt_6_simd(rt, prev, pq[0], pq[1], pq[2]);
        }
}

} // namespace MD_SIMD
