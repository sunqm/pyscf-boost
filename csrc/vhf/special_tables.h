#pragma once
#include <cstddef>

namespace jk_tables {

constexpr int kBoysGridPts = 2209;
constexpr int kBoysGridStride = 8;
constexpr double kBoysGridStep = 0.03125;

alignas(64) extern const double kBoysGrid[2209][8];
alignas(64) extern const double kBoysGridMid[2209][8];
alignas(64) extern const double kBoysGridHigh[2209][4];
alignas(64) extern const double kBoysAsym[13];
inline constexpr int kBoysTailCutoff[13] = {45,45,45,48,51,53,56,58,61,63,65,67,69};

constexpr int kRysXmax[14] = {0, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114};
constexpr int kRysVecW[14] = {0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28};

alignas(64) extern const double kRysZeroR[14][16];
alignas(64) extern const double kRysZeroW[14][16];

alignas(64) extern const double kRysTab_1[42][12][4];
alignas(64) extern const double kGHZ2_1[1];
alignas(64) extern const double kGHOmega_1[1];
alignas(64) extern const double kRysTab_2[48][12][4];
alignas(64) extern const double kGHZ2_2[2];
alignas(64) extern const double kGHOmega_2[2];
alignas(64) extern const double kRysTab_3[54][12][8];
alignas(64) extern const double kGHZ2_3[3];
alignas(64) extern const double kGHOmega_3[3];
alignas(64) extern const double kRysTab_4[60][12][8];
alignas(64) extern const double kGHZ2_4[4];
alignas(64) extern const double kGHOmega_4[4];
alignas(64) extern const double kRysTab_5[66][12][12];
alignas(64) extern const double kGHZ2_5[5];
alignas(64) extern const double kGHOmega_5[5];
alignas(64) extern const double kRysTab_6[72][12][12];
alignas(64) extern const double kGHZ2_6[6];
alignas(64) extern const double kGHOmega_6[6];
alignas(64) extern const double kRysTab_7[78][12][16];
alignas(64) extern const double kGHZ2_7[7];
alignas(64) extern const double kGHOmega_7[7];
alignas(64) extern const double kRysTab_8[84][12][16];
alignas(64) extern const double kGHZ2_8[8];
alignas(64) extern const double kGHOmega_8[8];
alignas(64) extern const double kRysTab_9[90][12][20];
alignas(64) extern const double kGHZ2_9[9];
alignas(64) extern const double kGHOmega_9[9];
alignas(64) extern const double kRysTab_10[96][12][20];
alignas(64) extern const double kGHZ2_10[10];
alignas(64) extern const double kGHOmega_10[10];
alignas(64) extern const double kRysTab_11[102][12][24];
alignas(64) extern const double kGHZ2_11[11];
alignas(64) extern const double kGHOmega_11[11];
alignas(64) extern const double kRysTab_12[108][12][24];
alignas(64) extern const double kGHZ2_12[12];
alignas(64) extern const double kGHOmega_12[12];
alignas(64) extern const double kRysTab_13[114][12][28];
alignas(64) extern const double kGHZ2_13[13];
alignas(64) extern const double kGHOmega_13[13];

extern const double* const kRysTabPtr[14];
extern const double* const kGHZ2Ptr[14];
extern const double* const kGHOmegaPtr[14];

} // namespace jk_tables
