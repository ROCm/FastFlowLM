cmake_minimum_required(VERSION 3.22)
project(adaptive_moe_tests LANGUAGES CXX)

add_executable(test_adaptive_moe_package package.cpp)
target_compile_features(test_adaptive_moe_package PRIVATE cxx_std_20)
target_include_directories(test_adaptive_moe_package PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")

enable_testing()
add_test(NAME adaptive_moe_package COMMAND test_adaptive_moe_package)

add_executable(test_adaptive_moe_ir routed_ir.cpp)
target_compile_features(test_adaptive_moe_ir PRIVATE cxx_std_20)
target_include_directories(test_adaptive_moe_ir PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
add_test(NAME adaptive_moe_ir COMMAND test_adaptive_moe_ir)

# Check the real split descriptions without linking or opening any runtime.
if(FLM_HIPEP_INCLUDE_DIR)
    target_include_directories(test_adaptive_moe_ir PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
    target_compile_definitions(test_adaptive_moe_ir PRIVATE FLM_TEST_HIPEP_DESCRIPTORS)
endif()
