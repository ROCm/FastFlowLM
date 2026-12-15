# Copyright (c) 2026 Advanced Micro Devices, Inc.

# Linux hip-ep installer: the usage lock that keeps `flm uninstall hipep` from removing a runtime a running
# flm has loaded, and what an uninstall leaves behind. The OGA libraries are empty files and the download is
# a stub, so this needs no GPU, no hip-ep package and no network, and builds with a plain C++20 compiler.
cmake_minimum_required(VERSION 3.22)
project(oga_hipep_linux_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT UNIX)
  message(FATAL_ERROR "The Linux hip-ep installer tests require Linux")
endif()

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_oga_hipep_linux
    test_oga_hipep_linux.cpp
    "${FLM_SOURCE_DIR}/common/oga/oga_api.cpp"
    "${FLM_SOURCE_DIR}/common/oga/oga_runtime_install_linux.cpp")
target_include_directories(test_oga_hipep_linux PRIVATE
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/pull")
target_link_libraries(test_oga_hipep_linux PRIVATE ${CMAKE_DL_LIBS})

enable_testing()
add_test(NAME test_oga_hipep_linux COMMAND test_oga_hipep_linux)
