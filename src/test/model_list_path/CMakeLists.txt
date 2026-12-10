# Where model_list.json is found, and whether finding it says so: `--json` output
# must stay one JSON document even when a caller merges stderr into stdout.
# Path lookup only: no NPU, no network. POSIX only; runs on Linux CI.
cmake_minimum_required(VERSION 3.22)
project(model_list_path_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_model_list_path
    test_model_list_path.cpp
    "${FLM_SOURCE_DIR}/common/utils.cpp")
# The stubs shadow the device runtime headers utils.hpp pulls in, so no XRT is needed.
target_include_directories(test_model_list_path PRIVATE
    "${FLM_SOURCE_DIR}/test/model_frontend/stubs"
    "${FLM_SOURCE_DIR}/include")
target_compile_definitions(test_model_list_path PRIVATE
    CMAKE_INSTALL_PREFIX="${CMAKE_CURRENT_BINARY_DIR}/missing-prefix"
    CMAKE_XCLBIN_PREFIX="${CMAKE_CURRENT_BINARY_DIR}/missing-assets")

enable_testing()
add_test(NAME test_model_list_path COMMAND test_model_list_path)
