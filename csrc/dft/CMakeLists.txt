set(LOCAL_XC_SRCS xc/pbe.cpp xc/b3lyp.cpp xc/r2scan.cpp xc/wb97.cpp)
set(XC_SRCS grids.cpp nr_numint.cpp grad_xc.cpp grad_vv10.cpp vv10.cpp gaussian.cpp ${LOCAL_XC_SRCS})
add_library(xc_avx2 OBJECT ${XC_SRCS})
add_library(xc_avx512 OBJECT ${XC_SRCS})

add_library(dft_boost SHARED
  dispatch.cpp
  $<TARGET_OBJECTS:xc_avx2>
  $<TARGET_OBJECTS:xc_avx512>
)

set(XC_FLAGS -O3 -fno-math-errno -ffp-contract=fast -fstrict-overflow)
target_compile_options(xc_avx2 PRIVATE ${ISA_AVX2} ${XC_FLAGS})
target_compile_options(xc_avx512 PRIVATE ${ISA_AVX512} ${XC_FLAGS})

set_target_properties(xc_avx2 xc_avx512 PROPERTIES CXX_VISIBILITY_PRESET hidden)
set_source_files_properties(gaussian.cpp grad_vv10.cpp ${LOCAL_XC_SRCS} PROPERTIES COMPILE_OPTIONS "-ffast-math")

target_link_libraries(xc_avx2 PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(xc_avx512 PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(dft_boost PRIVATE common_boost OpenMP::OpenMP_CXX)
