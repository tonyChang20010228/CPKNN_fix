cmake_minimum_required(VERSION 3.16)
project(cpknn CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# OpenFHE must be installed first (see README). Use -DCMAKE_PREFIX_PATH=<prefix> for a non-system install.
find_package(OpenFHE CONFIG REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenFHE_CXX_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenFHE_EXE_LINKER_FLAGS}")
# OpenFHE's flags include -Werror; keep the warnings but do not fail the build on them.
add_compile_options(-Wno-error)
include_directories(
    ${OPENMP_INCLUDES}
    ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/third-party/include
    ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke
    ${OpenFHE_INCLUDE}/binfhe
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/exp)
link_directories(${OpenFHE_LIBDIR} ${OPENMP_LIBRARIES})
# Find the libraries when OpenFHE is installed outside the system paths. libOPENFHEpke loads libOPENFHEbinfhe
# itself, and only DT_RPATH (not the default DT_RUNPATH) is searched for such indirect dependencies.
set(CMAKE_BUILD_RPATH ${OpenFHE_LIBDIR})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_link_options(-Wl,--disable-new-dtags)
endif()
link_libraries(${OpenFHE_SHARED_LIBRARIES})

set(CORE_SOURCES src/CloudEntities.cpp src/KeyManager.cpp src/Querist.cpp)

# Smallest end-to-end run of the protocol with the SIMD Bitonic top-K filter.
add_executable(cpknn_demo src/main.cpp ${CORE_SOURCES})
# The same protocol on a real data set (input: exp/export_simd_case.py).
add_executable(simd_e2e exp/simd_e2e.cpp ${CORE_SOURCES})
# Measurements: PRE, distance error, unit costs, corrected sort / argmax, small end-to-end runs.
add_executable(repro exp/repro_ch7.cpp ${CORE_SOURCES})
# Encrypted pivot-based ObliviousFilter prototype.
add_executable(qs_filter exp/qs_filter.cpp)
# Slot-packed Bitonic filter prototype (alternative design).
add_executable(packed_filter exp/packed_filter.cpp)
