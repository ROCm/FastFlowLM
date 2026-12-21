# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

cmake_minimum_required(VERSION 3.22)
project(qwen3_tts_npu VERSION 1.0.0 LANGUAGES CXX)

# Set build type to Release
set(CMAKE_BUILD_TYPE Release)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find and enable OpenMP for multi-threading
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found - enabling multi-threading support")
else()
    message(WARNING "OpenMP not found - optimized functions will run single-threaded")
endif()

# Force x64 architecture on Windows
if(WIN32)
    set(CMAKE_GENERATOR_PLATFORM x64)
    set(CMAKE_VS_PLATFORM_NAME "x64")
endif()

# Set output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/qwen3_tts_npu/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/qwen3_tts_npu/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/qwen3_tts_npu/lib)

# Force output directories to be absolute
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})

# ———————————————————————————————————————————————
# User-tweakable XRT settings (override on cmake command-line)
# ———————————————————————————————————————————————
option(FLM_USE_HRX "Build FLM engine libs against the HRX amdxdna runtime instead of XRT" OFF)
if(FLM_USE_HRX)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/flm_hrx.cmake)
    # Stale CMake cache can leak XRT headers into an HRX reconfigure.
    set(XRT_INCLUDE_DIR "" CACHE PATH "Where XRT headers live" FORCE)
    set(XRT_LIB_DIR "" CACHE PATH "Where XRT libs live" FORCE)
    set(FLM_NPU_CORE_LIB ${HRX_LIBRARIES})
    set(FLM_NPU_AIEBU_LIB "")
else()
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/flm_xrt_win.cmake)
    set(HRX_INCLUDE_DIRS "")
    set(FLM_NPU_CORE_LIB xrt_coreutil)
    set(FLM_NPU_AIEBU_LIB aiebu_static)
endif()

# ———————————————————————————————————————————————
# Sources: the same list as the Makefile's SOURCES
# ———————————————————————————————————————————————
set(SOURCES
    qwen3_tts_npu.cpp
    qwen3_tts_sampler.cpp
    codec/qwen3_tts_codec.cpp
    codec/qwen3_tts_conv.cpp
    cpu/qwen3_tts_cpu_math.cpp
    cpu/qwen3_tts_cpu_stack.cpp
    cpu/qwen3_tts_cpu_parts.cpp
    clone/qwen3_tts_clone_ops.cpp
    clone/qwen3_tts_speaker_encoder.cpp
    clone/qwen3_tts_codec_encoder.cpp
    npu/qwen3_tts_npu_talker.cpp
    npu/qwen3_tts_npu_cp.cpp
    ../qwen3_asr_npu/prefill/qwen3_asr_prefill_npu.cpp
)

# ———————————————————————————————————————————————
# Define the library
# ———————————————————————————————————————————————
add_library(qwen3_tts_npu SHARED ${SOURCES})

# HRX uses the dynamic CRT, the same one as flm and hrx. std::codecvt::id
# then stays in msvcp140.dll, so WINDOWS_EXPORT_ALL_SYMBOLS does not publish it.
# The XRT build links aiebu_static (/MT) and keeps the static CRT.
if(MSVC)
    if(FLM_USE_HRX)
        set_property(TARGET qwen3_tts_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        target_compile_options(qwen3_tts_npu PRIVATE $<$<CONFIG:Debug>:/MDd>$<$<NOT:$<CONFIG:Debug>>:/MD>)
    else()
        set_property(TARGET qwen3_tts_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        target_compile_options(qwen3_tts_npu PRIVATE /MT$<$<CONFIG:Debug>:d>)
    endif()
endif()

set_target_properties(qwen3_tts_npu PROPERTIES
    PREFIX ""
    SUFFIX ".dll"
    IMPORT_PREFIX ""
    IMPORT_SUFFIX ".lib"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/qwen3_tts_npu/lib"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/qwen3_tts_npu/lib"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/qwen3_tts_npu/lib"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

# ———————————————————————————————————————————————
# Library specific settings
# ———————————————————————————————————————————————
target_include_directories(qwen3_tts_npu PUBLIC
    ${CMAKE_SOURCE_DIR}/../../include
    ${CMAKE_SOURCE_DIR}
    ${XRT_INCLUDE_DIR} ${HRX_INCLUDE_DIRS} ${FLM_BOOST_INCLUDE_DIR}
)

target_compile_definitions(qwen3_tts_npu PUBLIC
    DISABLE_ABI_CHECK=1
    USEAVX2=1
    USEAVX512=1
    _WIN32
    __WINDOWS__
    _ENABLE_EXTENDED_ALIGNED_STORAGE
    NOMINMAX
)

# AVX-512 with BF16 (the host encoder and decoder use the bf16 dot products). No fast-math: the host path is compared
# against PyTorch's float32 and must not depend on the thread count. climits is force-included, as in the Makefile.
target_compile_options(qwen3_tts_npu PUBLIC
    $<$<BOOL:${MSVC}>:/arch:AVX512 /O2 /FIclimits>
    $<$<NOT:$<BOOL:${MSVC}>>:-mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -O3 -include climits>
)

# Add OpenMP compiler flags if available
if(OpenMP_CXX_FOUND)
    target_compile_options(qwen3_tts_npu PUBLIC
        $<$<BOOL:${MSVC}>:/openmp>
        $<$<NOT:$<BOOL:${MSVC}>>:-fopenmp>
    )
    target_link_libraries(qwen3_tts_npu PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    set_target_properties(qwen3_tts_npu PROPERTIES
        LINK_FLAGS "/MACHINE:X64"
    )
    # Add C++ standard library for RTTI and other symbols
    target_link_libraries(qwen3_tts_npu PUBLIC
        $<$<BOOL:${MSVC}>:msvcrt.lib>
    )
endif()

target_link_directories(qwen3_tts_npu PUBLIC
    ${XRT_LIB_DIR}
    ${FLM_AIEBU_LIB_DIR}
)

# The NPU runtime and mha (the prompt attention of the talker's prefill, from qwen3_asr_npu's prefill code).
set(MHA_LIB_PATH ${CMAKE_SOURCE_DIR}/../../build/lib/mha.lib)
if(NOT EXISTS ${MHA_LIB_PATH})
    message(WARNING "mha.lib not found at ${MHA_LIB_PATH}. Build mha first.")
endif()
target_link_libraries(qwen3_tts_npu PUBLIC
    ${FLM_NPU_CORE_LIB}
    ${FLM_NPU_AIEBU_LIB}
    ${MHA_LIB_PATH}
)

# Copy the built library to build/lib directory
add_custom_command(TARGET qwen3_tts_npu POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_SOURCE_DIR}/../../build/lib
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:qwen3_tts_npu>
        ${CMAKE_SOURCE_DIR}/../../build/lib/qwen3_tts_npu.dll
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_IMPORT_FILE:qwen3_tts_npu>
        ${CMAKE_SOURCE_DIR}/../../build/lib/qwen3_tts_npu.lib
)
