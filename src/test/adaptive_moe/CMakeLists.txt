cmake_minimum_required(VERSION 3.22)
project(adaptive_moe_tests LANGUAGES CXX)

enable_testing()
function(adaptive_test name source)
    add_executable(test_adaptive_moe_${name} ${source})
    target_compile_features(test_adaptive_moe_${name} PRIVATE cxx_std_20)
    target_include_directories(test_adaptive_moe_${name} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
    add_test(NAME adaptive_moe_${name} COMMAND test_adaptive_moe_${name})
endfunction()

adaptive_test(package package.cpp)
adaptive_test(prompt text_prompt.cpp)
adaptive_test(admission admission.cpp)
adaptive_test(placement placement.cpp)
adaptive_test(ir routed_ir.cpp)

# Check the real split descriptions without linking or opening any runtime.
if(FLM_HIPEP_INCLUDE_DIR)
    target_include_directories(test_adaptive_moe_ir PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
    target_compile_definitions(test_adaptive_moe_ir PRIVATE FLM_TEST_HIPEP_DESCRIPTORS)
endif()
