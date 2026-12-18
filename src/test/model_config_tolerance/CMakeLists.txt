# A model whose config.json is empty or corrupt (an interrupted download) must
# read as needing a re-pull rather than fail every status check. Downloader
# status logic only: no NPU, no network, so this builds and runs on Linux CI.
cmake_minimum_required(VERSION 3.22)
project(model_config_tolerance_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CURL REQUIRED)
set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_model_config_tolerance
    test_model_config_tolerance.cpp
    "${FLM_SOURCE_DIR}/pull/download_model.cpp"
    "${FLM_SOURCE_DIR}/pull/model_downloader.cpp"
    "${FLM_SOURCE_DIR}/pull/model_update.cpp"
    "${FLM_SOURCE_DIR}/common/utils.cpp")
# The stubs shadow the device runtime headers, so no XRT SDK is needed (same as
# src/test/model_frontend and src/test/ignore_eos).
target_include_directories(test_model_config_tolerance PRIVATE
    "${FLM_SOURCE_DIR}/test/model_frontend/stubs"
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/pull")
target_compile_definitions(test_model_config_tolerance PRIVATE
    CMAKE_INSTALL_PREFIX="${CMAKE_CURRENT_BINARY_DIR}"
    CMAKE_XCLBIN_PREFIX="${CMAKE_CURRENT_BINARY_DIR}/missing-assets"
    __FLM_VERSION__="1.0.3"
    __NPU_VERSION__="0.0.0.0")
target_link_libraries(test_model_config_tolerance PRIVATE CURL::libcurl)

enable_testing()
add_test(NAME test_model_config_tolerance COMMAND test_model_config_tolerance)
