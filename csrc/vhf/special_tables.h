#pragma once
#include <cstddef>

namespace jk_tables {

constexpr int kBoysGridPts = 2209;
constexpr int kBoysGridStride = 8;
constexpr double kBoysGridStep = 0.03125;

alignas(64) extern double kBoysGrid[2209][8];
alignas(64) extern double kBoysGridMid[2209][8];
alignas(64) extern double kBoysGridHigh[2209][4];
alignas(64) extern double kBoysAsym[13];
inline constexpr int kBoysTailCutoff[13] = {45,45,45,48,51,53,56,58,61,63,65,67,69};

constexpr int kRysXmax[14] = {0, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114};
constexpr int kRysVecW[14] = {0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28};

alignas(64) extern double kRysZeroR[14][16];
alignas(64) extern double kRysZeroW[14][16];

alignas(64) extern double kGHZ2[14][16];
alignas(64) extern double kGHOmega[14][16];
extern const double* kRysTabPtr[14];

void prepare_boys();
void prepare_rys(int max_roots);

} // namespace jk_tables
