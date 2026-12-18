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
    "${FLM_SOURCE_DIR}/common/AutoModel/model_backend.cpp")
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

# A pull request that adds an NPU engine has no library for it until its dev-kit swap
# commit (flm-dev-kit/AGENTS.md, "Prebuilt binaries"), and the link above fails without
# it. FLM_ENGINE_SWAP_PENDING_OK is for pull requests only (oga_hipep_tests.ps1
# -PendingSwapOk), as Build and Test allows a pending library on them alone
# (devkit_check.py --pending-ok) and its summary fails them until the swap commit. An
# engine pending its swap (engine_swap_pending.cmake) is then still registered, but with
# a factory that names none of its symbols (engine_swap_pending.hpp): the test reads
# every registration, configure warns, and ctest lists the link it did not make as
# skipped. The engine is still checked at compile time to fit FlmBackend, as the factory
# it replaces checked it. An engine whose library is missing for any other reason is
# linked as before, and the link fails.
option(FLM_ENGINE_SWAP_PENDING_OK
    "Link test_builtin_backends without the engine libraries pending a dev-kit swap" OFF)
if(FLM_ENGINE_SWAP_PENDING_OK)
    include("${CMAKE_CURRENT_LIST_DIR}/engine_swap_pending.cmake")
    set(FLM_BUILTIN_BACKENDS "${FLM_SOURCE_DIR}/common/AutoModel/builtin_backends.cpp")
    flm_engines_pending_swap(FLM_SWAP BUILTIN_BACKENDS "${FLM_BUILTIN_BACKENDS}"
        DEVKIT "${FLM_SOURCE_DIR}/../flm-dev-kit/FLM_DLL" LIBRARIES "${FLM_ENGINE_LIB_DIR}")
    foreach(engine IN LISTS FLM_SWAP_MISSING)
        message(WARNING "test_builtin_backends: src/lib/xrt has no ${engine}.lib, and it is not "
            "pending a dev-kit swap (src/lib/xrt has ${engine}.dll or lib${engine}.so, which a swap "
            "commit brings with it; no flm-dev-kit/FLM_DLL/engines.json engine ${engine} builds "
            "it; or builtin_backends.cpp includes no ${engine}.hpp): the link needs it")
    endforeach()
    if(FLM_SWAP_PENDING)
        set(FLM_SWAP_STUBS "${CMAKE_CURRENT_BINARY_DIR}/engine_swap_pending_list.hpp")
        set(stubs "// Generated by src/test/oga_hipep/CMakeLists.txt: the engines whose library\n")
        string(APPEND stubs "// is pending the dev-kit swap. Force-included into builtin_backends.cpp.\n")
        string(APPEND stubs "#include \"${CMAKE_CURRENT_LIST_DIR}/engine_swap_pending.hpp\"\n")
        foreach(engine header IN ZIP_LISTS FLM_SWAP_PENDING FLM_SWAP_HEADERS)
            string(APPEND stubs "#include \"${header}\"\nFLM_ENGINE_SWAP_PENDING(${engine})\n")
            add_test(NAME test_builtin_backends_links_${engine} COMMAND "${CMAKE_COMMAND}" -E echo
                "${engine}.lib is pending the dev-kit swap: test_builtin_backends is linked without it")
            set_tests_properties(test_builtin_backends_links_${engine} PROPERTIES
                SKIP_REGULAR_EXPRESSION "pending the dev-kit swap")
        endforeach()
        file(CONFIGURE OUTPUT "${FLM_SWAP_STUBS}" CONTENT "${stubs}" @ONLY)
        # /FI is the force-include of MSVC (and clang-cl); another compiler would take it for
        # a file name and fail on it, so configure stops here instead.
        if(MSVC)
            set_source_files_properties("${FLM_BUILTIN_BACKENDS}" PROPERTIES
                COMPILE_OPTIONS "/FI${FLM_SWAP_STUBS}")
        else()
            message(FATAL_ERROR "test_builtin_backends: the stubs of the engines pending a dev-kit "
                "swap are force-included with MSVC's /FI, which ${CMAKE_CXX_COMPILER_ID} does not "
                "take (GCC and Clang spell it -include)")
        endif()
        list(JOIN FLM_SWAP_PENDING ", " names)
        message(WARNING "test_builtin_backends: pending the dev-kit swap, so not linked: ${names}. "
            "Their families are still registered, with a factory that builds nothing "
            "(engine_swap_pending.hpp); ctest lists each link as skipped.")
    endif()
endif()
# How engine_swap_pending.cmake sorts the engines, checked on every run: CMake only.
add_test(NAME test_engine_swap_pending COMMAND "${CMAKE_COMMAND}"
    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/engine_swap_pending"
    -P "${CMAKE_CURRENT_LIST_DIR}/test_engine_swap_pending.cmake")
