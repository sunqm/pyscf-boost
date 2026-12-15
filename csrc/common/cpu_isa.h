#pragma once

// Shared by J/K and DFT. 0 = unsupported, 1 = AVX2, 2 = AVX-512.
extern "C" int boost_host_isa();
extern "C" int boost_get_isa();
extern "C" int boost_set_isa(int requested);
