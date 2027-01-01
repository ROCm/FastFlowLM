cmake_minimum_required(VERSION 3.22)
project(load_trace_tests LANGUAGES CXX)

add_executable(test_load_trace test_load_trace.cpp)
target_compile_features(test_load_trace PRIVATE cxx_std_20)
target_include_directories(test_load_trace PRIVATE ../../include)

enable_testing()
add_test(NAME test_load_trace COMMAND test_load_trace)
