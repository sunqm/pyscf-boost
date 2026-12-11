#pragma once

// Baseline x86-64 CPUID detection header.
// Include only from translation units compiled WITHOUT -mavx2 / -mavx512f
// so module load never SIGILLs on older x86-64 hosts.

namespace pyscf_boost {

// Returns 0 = unsupported, 1 = AVX2+FMA3+BMI2, 2 = AVX-512 (F/DQ/VL/BW).
inline int detect_host_isa() {
    static int cached = -1;
    if (cached >= 0) return cached;

    __builtin_cpu_init();
    const bool has_avx2 = __builtin_cpu_supports("avx2") &&
                          __builtin_cpu_supports("fma") &&
                          __builtin_cpu_supports("bmi2");
    const bool has_avx512 = has_avx2 &&
                            __builtin_cpu_supports("avx512f") &&
                            __builtin_cpu_supports("avx512dq") &&
                            __builtin_cpu_supports("avx512vl") &&
                            __builtin_cpu_supports("avx512bw");

    if (has_avx512) cached = 2;
    else if (has_avx2) cached = 1;
    else cached = 0;
    return cached;
}

// Resolve requested ISA (0 = auto, 1 = AVX2, 2 = AVX-512) against host support.
inline int resolve_isa(int requested_isa) {
    const int host = detect_host_isa();
    if (requested_isa == 0) return host;
    if (requested_isa == 1) return (host >= 1) ? 1 : 0;
    if (requested_isa == 2) return (host >= 2) ? 2 : 0;
    return 0;
}

} // namespace pyscf_boost
