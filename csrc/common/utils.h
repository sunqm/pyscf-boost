#pragma once

#include <cstdint>

// The caller reserves up to 63 extra bytes for alignment.
template<class T>
inline T *align64(T *ptr) {
    return reinterpret_cast<T *>((std::uintptr_t(ptr) + 63) & ~std::uintptr_t(63));
}
