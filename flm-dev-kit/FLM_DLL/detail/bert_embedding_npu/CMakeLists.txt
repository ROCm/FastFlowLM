# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

cmake_minimum_required(VERSION 3.22)
project(bert_embedding_npu VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(WIN32)
    set(CMAKE_GENERATOR_PLATFORM x64)
    set(CMAKE_VS_PLATFORM_NAME "x64")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/bert_embedding_npu/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/bert_embedding_npu/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/bert_embedding_npu/lib)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})

option(FLM_USE_HRX "Build FLM engine libs against the HRX amdxdna runtime instead of XRT" OFF)
if(FLM_USE_HRX)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/flm_hrx.cmake)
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

file(GLOB SOURCES "*.cpp")
file(GLOB HEADERS "../../include/*.hpp" "*.hpp")

add_library(bert_embedding_npu SHARED ${SOURCES} ${HEADERS})

if(MSVC)
    if(FLM_USE_HRX)
        set_property(TARGET bert_embedding_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        target_compile_options(bert_embedding_npu PRIVATE $<$<CONFIG:Debug>:/MDd>$<$<NOT:$<CONFIG:Debug>>:/MD>)
    else()
        set_property(TARGET bert_embedding_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        target_compile_options(bert_embedding_npu PRIVATE /MT$<$<CONFIG:Debug>:d>)
    endif()
endif()

set_target_properties(bert_embedding_npu PROPERTIES
    PREFIX ""
    SUFFIX ".dll"
    IMPORT_PREFIX ""
    IMPORT_SUFFIX ".lib"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/bert_embedding_npu/lib"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/bert_embedding_npu/lib"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/bert_embedding_npu/lib"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

target_include_directories(bert_embedding_npu PUBLIC
    ${CMAKE_SOURCE_DIR}/../../include
    ${XRT_INCLUDE_DIR} ${HRX_INCLUDE_DIRS} ${FLM_BOOST_INCLUDE_DIR}
)

target_compile_definitions(bert_embedding_npu PUBLIC
    DISABLE_ABI_CHECK=1
    USEAVX2=1
    USEAVX512=1
    _WIN32
    __WINDOWS__
    _ENABLE_EXTENDED_ALIGNED_STORAGE
)

target_compile_options(bert_embedding_npu PUBLIC
    $<$<BOOL:${MSVC}>:/arch:AVX512 /O2 /fp:fast>
    $<$<NOT:$<BOOL:${MSVC}>>:-mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -O3>
)

if(MSVC)
    set_target_properties(bert_embedding_npu PROPERTIES
        LINK_FLAGS "/MACHINE:X64"
    )
    target_link_libraries(bert_embedding_npu PUBLIC
        $<$<BOOL:${MSVC}>:msvcrt.lib>
    )
endif()

target_link_directories(bert_embedding_npu PUBLIC
    ${XRT_LIB_DIR}
    ${FLM_AIEBU_LIB_DIR}
)

set(Q4NPU_EXPRESS_LIB_PATH ${CMAKE_SOURCE_DIR}/../../build/lib/q4_npu_eXpress.lib)
if(EXISTS ${Q4NPU_EXPRESS_LIB_PATH})
    target_link_libraries(bert_embedding_npu PUBLIC
        ${FLM_NPU_CORE_LIB}
        ${FLM_NPU_AIEBU_LIB}
        ${Q4NPU_EXPRESS_LIB_PATH}
    )
else()
    message(WARNING "q4_npu_eXpress.lib not found at ${Q4NPU_EXPRESS_LIB_PATH}. Build q4nx first for full functionality.")
    target_link_libraries(bert_embedding_npu PUBLIC
        ${FLM_NPU_CORE_LIB}
    )
endif()

add_custom_command(TARGET bert_embedding_npu POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_SOURCE_DIR}/../../build/lib
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:bert_embedding_npu>
        ${CMAKE_SOURCE_DIR}/../../build/lib/bert_embedding_npu.dll
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_IMPORT_FILE:bert_embedding_npu>
        ${CMAKE_SOURCE_DIR}/../../build/lib/bert_embedding_npu.lib
)
