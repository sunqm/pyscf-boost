# Portable dual-ISA (AVX2+FMA3 & AVX-512) direct J/K library.
# Strictly zero -march=native; -fstrict-overflow placed last on every TU.

set(VHF_BASELINE_SRCS
  dispatch.cpp
)

set(VHF_SHARED_AVX2_SRCS
  md_pairdata.cpp
  generated/special_tables.cpp
  hrr_sph.cpp
  k_contract_sph.cpp
  driver_common.cpp
)

set(VHF_AVX2_SRCS
  generated/hgp_avx2.cpp
  generated/rys_avx2_0.cpp
  generated/rys_avx2_1.cpp
  generated/sp_avx2.cpp
  driver_avx2.cpp
)

set(VHF_AVX512_SRCS
  generated/hgp_avx512.cpp
  generated/rys_avx512_0.cpp
  generated/rys_avx512_1.cpp
  generated/sp_avx512.cpp
  driver_avx512.cpp
)

set(MD_SRCS md_tensors.cpp md_contract_j.cpp md_driver.cpp)
add_library(md_avx2 OBJECT ${MD_SRCS})
add_library(md_avx512 OBJECT ${MD_SRCS})

add_library(vhf_boost SHARED
  $<TARGET_OBJECTS:md_avx2>
  $<TARGET_OBJECTS:md_avx512>
  ${VHF_BASELINE_SRCS}
  ${VHF_SHARED_AVX2_SRCS}
  ${VHF_AVX2_SRCS}
  ${VHF_AVX512_SRCS}
)

set(FLAGS_BASELINE
  -O3 -fvisibility=hidden -fno-math-errno -fno-trapping-math
  -ffunction-sections -fdata-sections -g0 -fstrict-overflow
)

set(FLAGS_AVX2
  -O3 -mavx2 -mfma -mbmi -mbmi2
  -fno-math-errno -fno-trapping-math -ffp-contract=fast
  -fvisibility=hidden -ffunction-sections -fdata-sections -g0 -fstrict-overflow
)

set(FLAGS_AVX512
  -O3 -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma -mbmi -mbmi2
  -mprefer-vector-width=256
  -fno-math-errno -fno-trapping-math -ffp-contract=fast
  -fvisibility=hidden -ffunction-sections -fdata-sections -g0 -fstrict-overflow
)

target_link_libraries(md_avx2 PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(md_avx512 PRIVATE OpenMP::OpenMP_CXX)

target_compile_options(md_avx2 PRIVATE ${FLAGS_AVX2} -mtune=skylake)
target_compile_options(md_avx512 PRIVATE ${FLAGS_AVX512} -mtune=skylake-avx512)

set_source_files_properties(${VHF_BASELINE_SRCS} PROPERTIES COMPILE_OPTIONS "${FLAGS_BASELINE}")
set_source_files_properties(${VHF_SHARED_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "${FLAGS_AVX2}")
set_source_files_properties(${VHF_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "${FLAGS_AVX2}")
set_source_files_properties(${VHF_AVX512_SRCS} PROPERTIES COMPILE_OPTIONS "${FLAGS_AVX512}")

# OpenMP only on driver TUs (never needed in dispatch.cpp)
set_source_files_properties(driver_common.cpp driver_avx2.cpp driver_avx512.cpp
  PROPERTIES COMPILE_FLAGS "-fopenmp"
)

target_link_libraries(vhf_boost PRIVATE OpenMP::OpenMP_CXX)

if(APPLE)
  target_link_options(vhf_boost PRIVATE -Wl,-dead_strip -Wl,-x)
else()
  target_link_options(vhf_boost PRIVATE -Wl,--gc-sections -Wl,-s)
endif()

if(NOT SKBUILD)
  set_target_properties(vhf_boost PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/../pyscf_boost/_lib"
  )
endif()

install(TARGETS vhf_boost
  LIBRARY DESTINATION pyscf_boost/_lib
)
