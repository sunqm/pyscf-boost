cmake_minimum_required(VERSION 3.15)
project(pyscf_boost_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_VERBOSE_MAKEFILE OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

if(APPLE)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
  set(CMAKE_INSTALL_RPATH "@loader_path")
else()
  set(CMAKE_SKIP_BUILD_RPATH TRUE)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
  set(CMAKE_INSTALL_RPATH "\$ORIGIN")
endif()

if(NOT SKBUILD)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/../pyscf_boost/_lib")
endif()

add_library(common_boost SHARED common/cpu_isa.cpp)
add_subdirectory(vhf)
add_subdirectory(dft)

install(TARGETS common_boost vhf_boost dft_boost LIBRARY DESTINATION pyscf_boost/_lib)
