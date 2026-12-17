# Copyright (c) 2026 Advanced Micro Devices, Inc.

# The oga-hipep backend is Windows only, and so are its tests. test_oga_hipep
# runs on any Windows host: the OGA C API is a fake. The XRT and Boost headers
# are needed because causal_lm.hpp reaches them through the device runtime.
cmake_minimum_required(VERSION 3.22)
project(oga_hipep_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT WIN32)
  message(FATAL_ERROR "oga-hipep tests require Windows")
endif()

find_path(BOOST_INCLUDE_DIR NAMES boost/any.hpp
    HINTS "$ENV{CONDA_PREFIX}/Library/include"
          "$ENV{USERPROFILE}/anaconda3/Library/include" REQUIRED)
find_path(XRT_INCLUDE_DIR NAMES xrt/xrt_bo.h
    HINTS "$ENV{XRT_INCLUDE_DIR}"
          "C:/dev/XRT/src/runtime_src/core/include" REQUIRED)
set(XRT_LIB_DIR "${XRT_INCLUDE_DIR}/../lib" CACHE PATH "Where xrt_coreutil.lib lives")
find_path(CURL_INCLUDE_DIR NAMES curl/curl.h
    HINTS "$ENV{CONDA_PREFIX}/Library/include"
          "$ENV{USERPROFILE}/anaconda3/Library/include" REQUIRED)
find_library(CURL_LIBRARY NAMES libcurl curl
    HINTS "$ENV{CONDA_PREFIX}/Library/lib"
          "$ENV{USERPROFILE}/anaconda3/Library/lib" REQUIRED)
find_package(CURL REQUIRED)
set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

set(OGA_HIPEP_SOURCES
    "${FLM_SOURCE_DIR}/common/oga/oga_api.cpp"
    "${FLM_SOURCE_DIR}/common/oga/oga_runtime_install.cpp"
    "${FLM_SOURCE_DIR}/common/oga/oga_engine.cpp"
    "${FLM_SOURCE_DIR}/common/oga/oga_hipep_backend.cpp"
    "${FLM_SOURCE_DIR}/pull/download_model.cpp"
    "${FLM_SOURCE_DIR}/common/utils.cpp")

include(CTest)

function(add_oga_hipep_test name)
    add_executable(${name} ${name}.cpp ${OGA_HIPEP_SOURCES})
    target_include_directories(${name} PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../phi4_core"
        "${FLM_SOURCE_DIR}/include"
        "${FLM_SOURCE_DIR}/pull"
        "${BOOST_INCLUDE_DIR}"
        "${CURL_INCLUDE_DIR}"
        "${XRT_INCLUDE_DIR}")
    target_compile_definitions(${name} PRIVATE
        CMAKE_INSTALL_PREFIX="${FLM_SOURCE_DIR}/build"
        CMAKE_XCLBIN_PREFIX="${FLM_SOURCE_DIR}/xclbins"
        __FLM_VERSION__="test"
        __NPU_VERSION__="0.0.0.0"
        DEV_BUILD=1 __WINDOWS__
        USEAVX2=1 DISABLE_ABI_CHECK=1 _ENABLE_EXTENDED_ALIGNED_STORAGE WIN32_LEAN_AND_MEAN NOMINMAX)
    target_compile_options(${name} PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/wd4005 /wd4244>)
    target_link_directories(${name} PRIVATE "${XRT_LIB_DIR}")
    target_link_libraries(${name} PRIVATE CURL::libcurl xrt_coreutil version delayimp)
    # xrt_coreutil.dll comes with the NPU driver, which a CI runner lacks; the
    # tests never call into it, so load it only on first use.
    target_link_options(${name} PRIVATE "/DELAYLOAD:xrt_coreutil.dll")
endfunction()

add_oga_hipep_test(test_oga_hipep)
add_test(NAME test_oga_hipep COMMAND test_oga_hipep)

# test_builtin_backends reads the registrations the product ships, so it compiles the
# real builtin_backends.cpp, which names every NPU engine. Their import libraries are
# linked as flm links them: delay-loaded, with the STL data they export resolved from
# the MSVC runtime first. The test builds no engine, so no engine DLL is loaded and
# neither the NPU driver nor a GPU is needed.
add_oga_hipep_test(test_builtin_backends)
target_sources(test_builtin_backends PRIVATE
    "${FLM_SOURCE_DIR}/common/AutoModel/builtin_backends.cpp"
    "${FLM_SOURCE_DIR}/common/AutoModel/model_backend.cpp"
    # the aie4 engine loader the registrations call, and the NPU detection it reads
    "${FLM_SOURCE_DIR}/common/AutoModel/flm_backend.cpp"
    "${FLM_SOURCE_DIR}/common/npu_platform.cpp")
target_compile_definitions(test_builtin_backends PRIVATE FLM_ENABLE_OGA_HIPEP=1)
set(FLM_ENGINE_LIB_DIR "${FLM_SOURCE_DIR}/lib/xrt")
file(GLOB FLM_ENGINE_IMPORT_LIBS "${FLM_ENGINE_LIB_DIR}/*_npu.lib"
    "${FLM_ENGINE_LIB_DIR}/gemma4e_*.lib" "${FLM_ENGINE_LIB_DIR}/qwen3vl_flash.lib"
    "${FLM_ENGINE_LIB_DIR}/q4_npu_eXpress.lib")
list(REMOVE_DUPLICATES FLM_ENGINE_IMPORT_LIBS)
target_link_libraries(test_builtin_backends PRIVATE
    "$<IF:$<CONFIG:Debug>,msvcprtd,msvcprt>" ${FLM_ENGINE_IMPORT_LIBS})
foreach(engine_lib IN LISTS FLM_ENGINE_IMPORT_LIBS)
    get_filename_component(engine "${engine_lib}" NAME_WE)
    target_link_options(test_builtin_backends PRIVATE "/DELAYLOAD:${engine}.dll")
endforeach()
add_test(NAME test_builtin_backends COMMAND test_builtin_backends)
