cmake_minimum_required(VERSION 3.22)
project(phi4_core_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT WIN32)
  message(FATAL_ERROR "Phi-4 corelib tests currently require Windows")
endif()

find_path(RYZENAI_CORELIB_INCLUDE_DIR NAMES ryzenai/corelib.h REQUIRED)
find_path(BOOST_INCLUDE_DIR NAMES boost/program_options.hpp
    HINTS "$ENV{CONDA_PREFIX}/Library/include"
          "$ENV{USERPROFILE}/anaconda3/Library/include" REQUIRED)
find_path(XRT_INCLUDE_DIR NAMES xrt/xrt_bo.h
    HINTS "$ENV{XRT_INCLUDE_DIR}"
          "${CMAKE_CURRENT_LIST_DIR}/../../../../xrt_package/xrt/include"
          "C:/dev/XRT/src/runtime_src/core/include" REQUIRED)
find_path(CURL_INCLUDE_DIR NAMES curl/curl.h
    HINTS "$ENV{CONDA_PREFIX}/Library/include"
          "$ENV{USERPROFILE}/anaconda3/Library/include" REQUIRED)
find_library(CURL_LIBRARY NAMES libcurl curl
    HINTS "$ENV{CONDA_PREFIX}/Library/lib"
          "$ENV{USERPROFILE}/anaconda3/Library/lib" REQUIRED)
find_package(CURL REQUIRED)
set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")
set(CORELIB_SOURCES
    "${FLM_SOURCE_DIR}/common/core/corelib_api.cpp"
    "${FLM_SOURCE_DIR}/common/core/corelib_runtime.cpp")

# A synthetic mismatched copy proves that the adapter rejects header drift at
# compile time. The caller-provided header remains untouched.
# corelib.h only includes the per-area headers, so the whole tree is copied and
# the version is changed in the copy of corelib/base.h, which defines it.
set(WRONG_CORELIB_INCLUDE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/wrong-corelib-version/include")
file(REMOVE_RECURSE "${WRONG_CORELIB_INCLUDE_DIR}")
file(COPY "${RYZENAI_CORELIB_INCLUDE_DIR}/ryzenai" DESTINATION "${WRONG_CORELIB_INCLUDE_DIR}")
set(WRONG_CORELIB_VERSION_HEADER "${WRONG_CORELIB_INCLUDE_DIR}/ryzenai/corelib/base.h")
file(READ "${WRONG_CORELIB_VERSION_HEADER}" CORELIB_HEADER_TEXT)
string(REGEX REPLACE
    "#define RYZENAI_CORELIB_VERSION_PATCH[ \t]+[0-9]+"
    "#define RYZENAI_CORELIB_VERSION_PATCH 9999"
    WRONG_CORELIB_HEADER_TEXT "${CORELIB_HEADER_TEXT}")
if(WRONG_CORELIB_HEADER_TEXT STREQUAL CORELIB_HEADER_TEXT)
  message(FATAL_ERROR "No RYZENAI_CORELIB_VERSION_PATCH in corelib/base.h to mismatch")
endif()
file(WRITE "${WRONG_CORELIB_VERSION_HEADER}" "${WRONG_CORELIB_HEADER_TEXT}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/wrong-corelib-version/probe.cpp"
    "#define RYZENAI_CORELIB_STATIC 1\n#include \"core/corelib_api.hpp\"\n")
# The probe must compile against the real header, or its failure against the
# mismatched one proves nothing.
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
try_compile(CORELIB_PINNED_VERSION_ACCEPTED
    SOURCES "${CMAKE_CURRENT_BINARY_DIR}/wrong-corelib-version/probe.cpp"
    CMAKE_FLAGS
        "-DCMAKE_CXX_STANDARD=20"
        "-DINCLUDE_DIRECTORIES=${FLM_SOURCE_DIR}/include;${RYZENAI_CORELIB_INCLUDE_DIR}"
    OUTPUT_VARIABLE PINNED_CORELIB_COMPILE_OUTPUT)
if(NOT CORELIB_PINNED_VERSION_ACCEPTED)
  message(FATAL_ERROR "Corelib adapter rejected the header it is pinned to:\n"
                      "${PINNED_CORELIB_COMPILE_OUTPUT}")
endif()
try_compile(CORELIB_WRONG_VERSION_ACCEPTED
    SOURCES "${CMAKE_CURRENT_BINARY_DIR}/wrong-corelib-version/probe.cpp"
    CMAKE_FLAGS
        "-DCMAKE_CXX_STANDARD=20"
        "-DINCLUDE_DIRECTORIES=${FLM_SOURCE_DIR}/include;${WRONG_CORELIB_INCLUDE_DIR}"
    OUTPUT_VARIABLE WRONG_CORELIB_COMPILE_OUTPUT)
unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
if(CORELIB_WRONG_VERSION_ACCEPTED)
  message(FATAL_ERROR "Corelib adapter accepted a header it is not pinned to")
endif()
if(NOT WRONG_CORELIB_COMPILE_OUTPUT MATCHES "FastFlowLM requires ryzenai-corelib headers exactly")
  message(FATAL_ERROR "Corelib probe failed for a reason other than the pin:\n"
                      "${WRONG_CORELIB_COMPILE_OUTPUT}")
endif()

add_executable(test_corelib_api
    test_corelib_api.cpp fake_corelib.cpp ${CORELIB_SOURCES})
target_include_directories(test_corelib_api PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}"
    "${FLM_SOURCE_DIR}/include"
    "${RYZENAI_CORELIB_INCLUDE_DIR}")
target_compile_definitions(test_corelib_api PRIVATE
    RYZENAI_CORELIB_STATIC=1 FLM_CORELIB_TESTING=1)

add_executable(test_real_corelib test_real_corelib.cpp ${CORELIB_SOURCES})
target_include_directories(test_real_corelib PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}"
    "${FLM_SOURCE_DIR}/include"
    "${RYZENAI_CORELIB_INCLUDE_DIR}")
target_compile_definitions(test_real_corelib PRIVATE RYZENAI_CORELIB_STATIC=1)

# The backend registry is part of the frontend now; builtin_backends.cpp is not,
# because it names every prebuilt engine library. test_phi4_frontend.cpp supplies
# its own empty register_builtin_backends and registers stubs instead.
# automodel.cpp parses output and constrains decoding with the chat library;
# every target built from these sources also links flm_xgrammar.
include("${FLM_SOURCE_DIR}/common/chat/chat_sources.cmake")
set(PHI4_FRONTEND_SOURCES
    "${FLM_SOURCE_DIR}/common/AutoModel/automodel.cpp"
    "${FLM_SOURCE_DIR}/common/AutoModel/model_backend.cpp"
    "${FLM_SOURCE_DIR}/common/AutoModel/modeling_phi4.cpp"
    "${FLM_SOURCE_DIR}/common/prefix_slot_cache.cpp"
    ${FLM_CHAT_SOURCES})

add_executable(test_phi4_frontend
    test_phi4_frontend.cpp fake_corelib.cpp
    ${PHI4_FRONTEND_SOURCES}
    ${CORELIB_SOURCES})
target_include_directories(test_phi4_frontend PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}"
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/server"
    "${FLM_SOURCE_DIR}/pull"
    "${FLM_SOURCE_DIR}/runner"
    "${FLM_SOURCE_DIR}/../third_party/tokenizers-cpp/include"
    "${RYZENAI_CORELIB_INCLUDE_DIR}"
    "${BOOST_INCLUDE_DIR}"
    "${XRT_INCLUDE_DIR}")
target_compile_definitions(test_phi4_frontend PRIVATE
    FLM_ENABLE_CORE=1 FLM_CORELIB_TESTING=1
    RYZENAI_CORELIB_STATIC=1 DEV_BUILD=1 __WINDOWS__ USEAVX2=1
    DISABLE_ABI_CHECK=1 _ENABLE_EXTENDED_ALIGNED_STORAGE
    WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(test_phi4_frontend PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/wd4005 /wd4244>)
target_link_directories(test_phi4_frontend PRIVATE "${XRT_INCLUDE_DIR}/../lib")
target_link_libraries(test_phi4_frontend PRIVATE xrt_coreutil flm_xgrammar)

add_executable(test_model_downloader
    test_model_downloader.cpp
    "${FLM_SOURCE_DIR}/pull/download_model.cpp"
    "${FLM_SOURCE_DIR}/pull/model_downloader.cpp"
    "${FLM_SOURCE_DIR}/pull/model_update.cpp"
    "${FLM_SOURCE_DIR}/common/utils.cpp")
target_include_directories(test_model_downloader PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}"
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/pull"
    "${BOOST_INCLUDE_DIR}"
    "${XRT_INCLUDE_DIR}")
target_compile_definitions(test_model_downloader PRIVATE
    FLM_SOURCE_DIR="${FLM_SOURCE_DIR}"
    CMAKE_INSTALL_PREFIX="${FLM_SOURCE_DIR}/build"
    # Compatibility checks inspect model metadata only. A deliberately absent
    # asset prefix keeps this hardware-free test honest about that boundary.
    CMAKE_XCLBIN_PREFIX="${CMAKE_CURRENT_BINARY_DIR}/missing-assets"
    __FLM_VERSION__="1.0.3"
    __NPU_VERSION__="0.0.0.0"
    __WINDOWS__ USEAVX2=1 DISABLE_ABI_CHECK=1 _ENABLE_EXTENDED_ALIGNED_STORAGE
    WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(test_model_downloader PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/wd4005 /wd4244>)
target_link_libraries(test_model_downloader PRIVATE CURL::libcurl)

add_executable(test_phi4_frontend_off
    test_phi4_frontend.cpp
    ${PHI4_FRONTEND_SOURCES})
target_include_directories(test_phi4_frontend_off PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}"
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/server"
    "${FLM_SOURCE_DIR}/pull"
    "${FLM_SOURCE_DIR}/runner"
    "${FLM_SOURCE_DIR}/../third_party/tokenizers-cpp/include"
    "${BOOST_INCLUDE_DIR}"
    "${XRT_INCLUDE_DIR}")
target_compile_definitions(test_phi4_frontend_off PRIVATE
    FLM_CORELIB_TESTING=1 DEV_BUILD=1 __WINDOWS__ USEAVX2=1
    DISABLE_ABI_CHECK=1 _ENABLE_EXTENDED_ALIGNED_STORAGE
    WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(test_phi4_frontend_off PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/wd4005 /wd4244>)
target_link_directories(test_phi4_frontend_off PRIVATE "${XRT_INCLUDE_DIR}/../lib")
target_link_libraries(test_phi4_frontend_off PRIVATE xrt_coreutil flm_xgrammar)

# Compile the actual production frontend translation units in both feature modes.

set(FLM_PRODUCTION_FRONTEND_SOURCES
    ${PHI4_FRONTEND_SOURCES}
    "${FLM_SOURCE_DIR}/common/AutoModel/builtin_backends.cpp"
    "${FLM_SOURCE_DIR}/runner/runner.cpp"
    "${FLM_SOURCE_DIR}/server/rest_handler.cpp"
    "${FLM_SOURCE_DIR}/server/server_routes.cpp"
    "${FLM_SOURCE_DIR}/server/server.cpp")
function(add_frontend_compile_guard TARGET_NAME ENABLE_CORELIB)
  add_library(${TARGET_NAME} OBJECT ${FLM_PRODUCTION_FRONTEND_SOURCES})
  target_include_directories(${TARGET_NAME} PRIVATE
      "${FLM_SOURCE_DIR}/include"
      "${FLM_SOURCE_DIR}/runner"
      "${FLM_SOURCE_DIR}/server"
      "${FLM_SOURCE_DIR}/pull"
      "${FLM_SOURCE_DIR}/../third_party/tokenizers-cpp/include"
      "${BOOST_INCLUDE_DIR}"
      "${XRT_INCLUDE_DIR}")
  target_compile_definitions(${TARGET_NAME} PRIVATE
      DEV_BUILD=1 __WINDOWS__ USEAVX2=1 DISABLE_ABI_CHECK=1
      _ENABLE_EXTENDED_ALIGNED_STORAGE WIN32_LEAN_AND_MEAN NOMINMAX
      __FLM_VERSION__="test" __NPU_VERSION__="0.0.0.0"
      CMAKE_INSTALL_PREFIX="${FLM_SOURCE_DIR}/build"
      CMAKE_XCLBIN_PREFIX="${FLM_SOURCE_DIR}/xclbins")
  target_compile_options(${TARGET_NAME} PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/wd4005 /wd4244>)
  # for xgrammar's headers, which chat_grammar.cpp includes
  target_link_libraries(${TARGET_NAME} PRIVATE flm_xgrammar)
  if(ENABLE_CORELIB)
    target_sources(${TARGET_NAME} PRIVATE
        "${FLM_SOURCE_DIR}/common/models/phi4/core/dev04/phi4_core_backend.cpp")
    target_compile_definitions(${TARGET_NAME} PRIVATE
        FLM_ENABLE_CORE=1)
    target_include_directories(${TARGET_NAME} PRIVATE
        "${RYZENAI_CORELIB_INCLUDE_DIR}")
  endif()
endfunction()

# The OFF target deliberately has no RYZENAI_CORELIB_INCLUDE_DIR.
add_frontend_compile_guard(phi4_frontend_compile_off FALSE)
add_frontend_compile_guard(phi4_frontend_compile_on TRUE)

include(CTest)
add_test(NAME test_corelib_api COMMAND test_corelib_api)
add_test(NAME test_real_corelib COMMAND test_real_corelib)
add_test(NAME test_phi4_frontend COMMAND test_phi4_frontend)
add_test(NAME test_phi4_frontend_off COMMAND test_phi4_frontend_off)
add_test(NAME test_model_downloader COMMAND test_model_downloader)
# `flm pull --dry-run` end to end needs a built flm, which this project does not
# build: pass -DFLM_EXECUTABLE=<path to flm> to run it.
set(FLM_EXECUTABLE "" CACHE FILEPATH "Built flm for test_pull_dry_run_cli")
if(FLM_EXECUTABLE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME test_pull_dry_run_cli
      COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_LIST_DIR}/test_pull_dry_run_cli.py" "${FLM_EXECUTABLE}")
endif()
set_tests_properties(test_real_corelib PROPERTIES SKIP_RETURN_CODE 77)
