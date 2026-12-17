cmake_minimum_required(VERSION 3.22)
project(adaptive_moe_tests LANGUAGES CXX)

add_executable(test_adaptive_moe_package package.cpp)
target_compile_features(test_adaptive_moe_package PRIVATE cxx_std_20)
target_include_directories(test_adaptive_moe_package PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")

enable_testing()
add_test(NAME adaptive_moe_package COMMAND test_adaptive_moe_package)
