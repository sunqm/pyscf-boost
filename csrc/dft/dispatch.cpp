#include "../common/cpu_isa.h"

extern "C" int dft_resolve_isa(int requested) {
    return pyscf_boost::resolve_isa(requested);
}
