// Use baseline flags so CPU detection runs safely on older CPUs.
#include "cpu_isa.h"
#include <atomic>

namespace {

int detect_host_isa() {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("bmi") || !__builtin_cpu_supports("bmi2"))
        return 0;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512cd"))
        return 2;
    return 1;
}

const int host_isa = detect_host_isa();
std::atomic<int> selected_isa{host_isa};

} // namespace

extern "C" int boost_host_isa() {
    return host_isa;
}

extern "C" int boost_get_isa() {
    return selected_isa.load(std::memory_order_relaxed);
}

extern "C" int boost_set_isa(int requested) {
    // Zero is an input command only. Resolve auto before publishing the state.
    if (requested < 0 || requested > host_isa) return -1;
    const int isa = requested == 0 ? host_isa : requested;
    selected_isa.store(isa, std::memory_order_relaxed);
    return isa;
}
