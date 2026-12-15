# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Windows (MSVC) build of the aie4 Qwen3.5 engine: qwen3_5vl_npu_aie4.dll + .lib.
# Linux uses the Makefile. The same flags as the Makefile's Windows branch.
#
#   cmake -S . -B ../build/qwen3_5vl_npu/msvc -A x64 [-DQWEN3_5VL_OPS_DIR=<ops folder>]
#   cmake --build ../build/qwen3_5vl_npu/msvc --config Release
#   cmake --build ../build/qwen3_5vl_npu/msvc --config Release --target flm_install
#
# The op headers come from `make copy` on Linux (build/qwen3_5vl_npu/ops/<set>/<op>/pkg/<op>/include).
# Copy that ops folder here, or point QWEN3_5VL_OPS_DIR at it. The programs (images) are
# not built here; flm_install copies the library only.
cmake_minimum_required(VERSION 3.22)
project(qwen3_5vl_npu_aie4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT MSVC)
    message(FATAL_ERROR "CMakeLists.txt is the Windows (MSVC) build; on Linux use the Makefile.")
endif()

# FastFlowLM's name for this engine: flm loads qwen3_5vl_npu_aie4.dll
set(LIB_NAME qwen3_5vl_npu_aie4)

get_filename_component(AIE4_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(FLM_DLL "${AIE4_ROOT}/../FLM_DLL" ABSOLUTE)
get_filename_component(FLM_REPO "${AIE4_ROOT}/../.." ABSOLUTE)
set(FINAL_LIB_DIR "${AIE4_ROOT}/build/lib")
set(QWEN3_5VL_OPS_DIR "${AIE4_ROOT}/build/qwen3_5vl_npu/ops" CACHE PATH "The ops folder of a Linux `make copy`")

# XRT headers and xrt_coreutil.lib only (no aiebu, no Boost: /Zc:__cplusplus below)
set(FLM_XRT_WIN_XRT_ONLY ON)
include(${FLM_DLL}/cmake/flm_xrt_win.cmake)

# A set's op header folders: <ops>/<set>/<op>/pkg/<pkg>/include
function(op_include_dirs set_name out_var)
    file(GLOB dirs LIST_DIRECTORIES true "${QWEN3_5VL_OPS_DIR}/${set_name}/*/pkg/*/include")
    if(NOT dirs)
        message(FATAL_ERROR "No op headers in ${QWEN3_5VL_OPS_DIR}/${set_name}: run `make copy` on Linux "
                            "and copy its build/qwen3_5vl_npu/ops folder here, or pass -DQWEN3_5VL_OPS_DIR=<folder>.")
    endif()
    set(${out_var} ${dirs} PARENT_SCOPE)
endfunction()
op_include_dirs(common COMMON_OP_INCLUDES)

# the aie4 headers sit in aie4/ folders (npu_utils/aie4, q4nx/aie4), the same
# paths as in FastFlowLM's src/include, so they never clash with FLM_DLL/include
set(ENGINE_INCLUDES
    ${AIE4_ROOT}/include
    ${AIE4_ROOT}/launchlib/include
    ${FLM_DLL}/include
    ${FLM_DLL}/detail/q4nx
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${XRT_INCLUDE_DIR}
)
set(ENGINE_DEFINES
    DISABLE_ABI_CHECK=1
    _ENABLE_EXTENDED_ALIGNED_STORAGE
    __WINDOWS__
    _CRT_SECURE_NO_WARNINGS
    _CRT_NONSTDC_NO_WARNINGS
)
set(ENGINE_OPTIONS /EHsc /O2 /bigobj /Zc:__cplusplus /permissive- /openmp:experimental /arch:AVX512 /W3 /wd4849)

# Static CRT (/MT) like FLM's other XRT engine DLLs
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

add_library(${LIB_NAME} SHARED qwen3_5vl_npu.cpp)
target_include_directories(${LIB_NAME} PRIVATE ${ENGINE_INCLUDES})
target_compile_definitions(${LIB_NAME} PRIVATE ${ENGINE_DEFINES})
target_compile_options(${LIB_NAME} PRIVATE ${ENGINE_OPTIONS})

# qwen3_5vl_size.cpp once a size, in its own namespace, against that size's op headers
foreach(size 2 4)
    op_include_dirs(${size}b SIZE_OP_INCLUDES)
    set(size_target qwen3_5vl_${size}b)
    add_library(${size_target} OBJECT qwen3_5vl_size.cpp)
    target_include_directories(${size_target} PRIVATE ${ENGINE_INCLUDES} ${COMMON_OP_INCLUDES} ${SIZE_OP_INCLUDES})
    target_compile_definitions(${size_target} PRIVATE ${ENGINE_DEFINES}
        QWEN3_5VL_SIZE=${size} QWEN3_5VL_NAMESPACE=qwen3_5vl_${size}b)
    target_compile_options(${size_target} PRIVATE ${ENGINE_OPTIONS})
    target_sources(${LIB_NAME} PRIVATE $<TARGET_OBJECTS:${size_target}>)
endforeach()

# Exports: flm only calls flm_engine_create and qwen3_5vl_state_api, then virtual functions
set_target_properties(${LIB_NAME} PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${FINAL_LIB_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${FINAL_LIB_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${FINAL_LIB_DIR}"
    LINK_FLAGS "/MACHINE:X64"
)
target_link_directories(${LIB_NAME} PRIVATE ${XRT_LIB_DIR})
target_link_libraries(${LIB_NAME} PRIVATE xrt_coreutil)

# The library into FastFlowLM's src/lib/xrt (as the Makefile's `make install`, without the images)
add_custom_target(flm_install
    COMMAND ${CMAKE_COMMAND} -E make_directory ${FLM_REPO}/src/lib/xrt
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:${LIB_NAME}> ${FLM_REPO}/src/lib/xrt/
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_LINKER_FILE:${LIB_NAME}> ${FLM_REPO}/src/lib/xrt/
    DEPENDS ${LIB_NAME}
)
