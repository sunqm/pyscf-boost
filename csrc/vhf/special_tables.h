#pragma once
#include <cstddef>

namespace jk_tables {

// Row i samples x = i/32. Include both endpoints through the largest
// tail cutoff, so 69*32+1 rows cover every SIMD order. Split the orders
// into F0..F7, F8..F15 and F16..F19 to keep low orders on one cache line.
constexpr int kBoysGridPts = 2209;
constexpr int kBoysGridStride = 8;
constexpr double kBoysGridStep = 0.03125;

alignas(64) extern double kBoysGrid[2209][8];
alignas(64) extern double kBoysGridMid[2209][8];
alignas(64) extern double kBoysGridHigh[2209][4];
alignas(64) extern double kBoysAsym[13];
inline constexpr int kBoysTailCutoff[13] = {45,45,45,48,51,53,56,58,61,63,65,67,69};

// Index by root count n=1..13. Below kRysXmax[n], kRysTabPtr[n] stores
// [unit interval][power 0..11][root0, weight0, ...] in ascending powers
// about the interval midpoint. Round each 2*n row up to four doubles
// for aligned AVX2 loads. At and above the cutoff use the asymptotic rule.
constexpr int kRysXmax[14] = {0, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114};
constexpr int kRysVecW[14] = {0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28};

alignas(64) extern double kRysZeroR[14][16];
alignas(64) extern double kRysZeroW[14][16];

alignas(64) extern double kGHZ2[14][16];
alignas(64) extern double kGHOmega[14][16];
extern const double* kRysTabPtr[14];

// J requires only Boys values. K cache construction also prepares every
// regular Rys order through max_roots. Each table is built once per process
// and shared by both ISAs. Mixed-range cells have a separate lifetime.
void prepare_boys();
void prepare_rys(int max_roots);

} // namespace jk_tables
