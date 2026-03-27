cmake_minimum_required(VERSION 3.14)
project(singleTargetTrackers
    VERSION 0.1.0
    LANGUAGES CXX
    DESCRIPTION "Header-only C++ library for single-target tracking filters"
    HOMEPAGE_URL "https://github.com/daniel12997/singleTargetTrackers"
)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strict warnings — all code must compile warning-free
# Note: -Wconversion and -Wsign-conversion are intentional. All loop counters
# must use arma::uword (not int) when indexing Armadillo containers to avoid
# signed/unsigned conversion warnings treated as errors.
# Apply these settings only to our own code (not external dependencies)
set(STT_STRICT_FLAGS -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion -Wshadow)

# Sanitizers for test builds (ASan + UBSan)
option(STT_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" ON)
if(STT_ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g3)
    add_link_options(-fsanitize=address,undefined)
endif()

# CPM package manager
include(cmake/CPM.cmake)

# Armadillo via CPM (source moved to GitLab)
CPMAddPackage(
    NAME armadillo
    GIT_REPOSITORY https://gitlab.com/conradsnicta/armadillo-code.git
    GIT_TAG 14.6.2
    OPTIONS
        "BUILD_SMOKE_TEST OFF"
)

# Header-only library target
add_library(stt INTERFACE)
target_include_directories(stt INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(stt INTERFACE armadillo)
# Apply strict warnings to stt consumers (our tests)
target_compile_options(stt INTERFACE ${STT_STRICT_FLAGS})

# Testing
option(STT_BUILD_TESTS "Build tests" ON)
if(STT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Examples
option(STT_BUILD_EXAMPLES "Build example programs" ON)
if(STT_BUILD_EXAMPLES)
    # Helper to build an example
    function(stt_add_example EXAMPLE_NAME EXAMPLE_SOURCE)
        add_executable(${EXAMPLE_NAME} ${EXAMPLE_SOURCE})
        target_link_libraries(${EXAMPLE_NAME} PRIVATE stt)
    endfunction()

    stt_add_example(ekf_cv_azelr_ned examples/ekf_cv_azelr_ned.cpp)
    stt_add_example(ukf_ca_azel_ecef examples/ukf_ca_azel_ecef.cpp)
    stt_add_example(pf_ctrv_range_fsd examples/pf_ctrv_range_fsd.cpp)
    stt_add_example(imm_ekf_azel_range_rate_enu examples/imm_ekf_azel_range_rate_enu.cpp)
    stt_add_example(sensor_covariance_augmented examples/sensor_covariance_augmented.cpp)
    stt_add_example(sensor_covariance_meas_noise examples/sensor_covariance_meas_noise.cpp)
endif()
