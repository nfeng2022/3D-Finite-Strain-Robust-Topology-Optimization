cmake_minimum_required(VERSION 3.16)
project(rto3d_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(rto3d INTERFACE)
target_include_directories(rto3d INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(Threads REQUIRED)
target_link_libraries(rto3d INTERFACE Threads::Threads)

if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(rto3d INTERFACE ${ACCELERATE_FRAMEWORK})
    target_compile_options(rto3d INTERFACE -O3 -mcpu=native)
else()
    find_package(Eigen3 3.3 REQUIRED NO_MODULE)
    target_compile_definitions(rto3d INTERFACE RTO3D_USE_EIGEN)
    target_link_libraries(rto3d INTERFACE Eigen3::Eigen)
    target_compile_options(rto3d INTERFACE -O3 -march=native)
endif()

add_executable(rto3d_cli src/main.cpp)
target_link_libraries(rto3d_cli PRIVATE rto3d)

add_executable(test_cpp_3d tests/test_cpp_3d.cpp)
target_link_libraries(test_cpp_3d PRIVATE rto3d)

enable_testing()
add_test(NAME test_cpp_3d COMMAND test_cpp_3d)
