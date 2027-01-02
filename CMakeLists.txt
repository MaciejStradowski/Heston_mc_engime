cmake_minimum_required(VERSION 3.22)
project(heston_mc_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Zglobalizowane ostrzeżenia

add_library(heston_warnings INTERFACE)
if(MSVC)
    target_compile_options(heston_warnings INTERFACE /W4 /permissive-)
else()
    target_compile_options(heston_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

# Podstawa biblioteki

find_package(Threads REQUIRED)

add_library(heston_core INTERFACE)
target_include_directories(heston_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(heston_core INTERFACE heston_warnings Threads::Threads)

# Launcher

add_executable(heston_cli src/main.cpp)
target_link_libraries(heston_cli PRIVATE heston_core)

# Testy jednostkowe

include(CTest)
option(HESTON_BUILD_BENCHMARKS "Build Google Benchmark targets" ON)

if(BUILD_TESTING OR HESTON_BUILD_BENCHMARKS)
    include(FetchContent)
endif()

if(BUILD_TESTING)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.7.1
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(heston_tests
        tests/test_types.cpp
        tests/test_rng.cpp
        tests/test_distributions.cpp
        tests/test_black_scholes.cpp
        tests/test_black_scholes_asian.cpp
        tests/test_heston_cf.cpp
        tests/test_heston_cos_pricer.cpp
        tests/test_heston_mc_pricer.cpp
        tests/test_stepper.cpp
        tests/test_euler_stepper.cpp
        tests/test_milstein_stepper.cpp
        tests/test_aes_stepper.cpp
        tests/test_qe_stepper.cpp
        tests/test_parallel.cpp
    )
    target_link_libraries(heston_tests PRIVATE heston_core Catch2::Catch2WithMain)

    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
    include(Catch)
    catch_discover_tests(heston_tests)
endif()

if(HESTON_BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        benchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.1
    )
    FetchContent_MakeAvailable(benchmark)

    add_executable(heston_benchmarks
        benchmarks/bench_core.cpp
    )

    target_link_libraries(heston_benchmarks PRIVATE
        heston_core
        benchmark::benchmark_main
    )

    add_executable(heston_convergence
        benchmarks/convergence.cpp
    )

    target_link_libraries(heston_convergence PRIVATE
        heston_core
    )

    add_executable(heston_scaling
        benchmarks/scaling.cpp
    )

    target_link_libraries(heston_scaling PRIVATE
        heston_core
    )

    add_executable(heston_comparison
        benchmarks/comparison.cpp
    )

    target_link_libraries(heston_comparison PRIVATE
        heston_core
    )


endif()