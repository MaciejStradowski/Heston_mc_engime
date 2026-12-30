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

add_library(heston_core INTERFACE)
target_include_directories(heston_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(heston_core INTERFACE heston_warnings)

# Launcher

add_executable(heston_cli src/main.cpp)
target_link_libraries(heston_cli PRIVATE heston_core)

# Testy jednostkowe

include(CTest)
if(BUILD_TESTING)
    include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.7.1
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(heston_tests
        tests/test_smoke.cpp
        tests/test_types.cpp
        tests/test_rng.cpp
        tests/test_distributions.cpp
    )
    target_link_libraries(heston_tests PRIVATE heston_core Catch2::Catch2WithMain)

    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
    include(Catch)
    catch_discover_tests(heston_tests)
endif()