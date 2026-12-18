# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# cmake -DWORK_DIR=<dir> -P test_engine_swap_pending.cmake
#
# flm_engines_pending_swap (engine_swap_pending.cmake) on small trees written under
# WORK_DIR, and on this checkout's builtin_backends.cpp and dev kit. ctest runs it as
# test_engine_swap_pending; it needs CMake only, so it also runs off Windows.
cmake_minimum_required(VERSION 3.22)
include("${CMAKE_CURRENT_LIST_DIR}/engine_swap_pending.cmake")
get_filename_component(repo "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT WORK_DIR)
    message(FATAL_ERROR "usage: cmake -DWORK_DIR=<dir> -P test_engine_swap_pending.cmake")
endif()

function(expect what actual expected)
    if(NOT "${actual}" STREQUAL "${expected}")
        message(FATAL_ERROR "${what}: got '${actual}', expected '${expected}'")
    endif()
endfunction()

# old_npu is registered once and new_npu twice; gone_npu only in comments.
set(builtin [=[
#include "AutoModel/flm_backend.hpp"
#include "models/old/flm/aie2p/old_npu.hpp"
#include "models/new/flm/aie2p/new_npu.hpp"
// #include "models/gone/flm/aie2p/gone_npu.hpp"

void register_builtin_backends(BackendRegistry& registry) {
    RegisterFlm<old_npu>(registry, "old");
    RegisterFlm<new_npu>(registry, "new");   // the same engine as RegisterFlm<gone_npu> was
    RegisterFlm<new_npu>(registry, "new-draft");
    // RegisterFlm<gone_npu>(registry, "gone");
}
]=])

# check(<name> [NO_HEADER] ENGINES <engines.json engines> BUILDS <unit>=<library>...
#       LIBRARIES <files in src/lib/xrt> PENDING ... HEADERS ... MISSING ...)
# Writes the tree under WORK_DIR/<name> (NO_HEADER: builtin_backends.cpp does not include
# new_npu.hpp) and expects flm_engines_pending_swap to sort the engines so.
function(check name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "NO_HEADER" ""
        "ENGINES;BUILDS;LIBRARIES;PENDING;HEADERS;MISSING")
    set(dir "${WORK_DIR}/${name}")
    file(REMOVE_RECURSE "${dir}")
    set(source "${builtin}")
    if(arg_NO_HEADER)
        string(REPLACE "#include \"models/new/flm/aie2p/new_npu.hpp\"\n" "" source "${source}")
    endif()
    file(WRITE "${dir}/builtin_backends.cpp" "${source}")
    set(json "{\"engines\": {")
    set(separator "")
    foreach(engine IN LISTS arg_ENGINES)
        string(APPEND json "${separator}\"${engine}\": {\"families\": [], \"models\": [], \"uses\": []}")
        set(separator ", ")
    endforeach()
    file(WRITE "${dir}/FLM_DLL/engines.json" "${json}}}\n")
    foreach(build IN LISTS arg_BUILDS)
        string(REPLACE "=" ";" build "${build}")
        list(GET build 0 unit)
        list(GET build 1 library)
        file(WRITE "${dir}/FLM_DLL/detail/${unit}/CMakeLists.txt"
            "# add_library(${unit} SHARED) is in a comment\nadd_library(${library} SHARED \${SOURCES})\n")
    endforeach()
    file(MAKE_DIRECTORY "${dir}/lib")
    foreach(library IN LISTS arg_LIBRARIES)
        file(WRITE "${dir}/lib/${library}" "")
    endforeach()

    flm_engines_pending_swap(got BUILTIN_BACKENDS "${dir}/builtin_backends.cpp"
        DEVKIT "${dir}/FLM_DLL" LIBRARIES "${dir}/lib")
    expect("${name}: registered" "${got_REGISTERED}" "new_npu;old_npu")
    expect("${name}: pending" "${got_PENDING}" "${arg_PENDING}")
    expect("${name}: headers" "${got_HEADERS}" "${arg_HEADERS}")
    expect("${name}: missing" "${got_MISSING}" "${arg_MISSING}")
endfunction()

set(devkit ENGINES old_npu new_npu BUILDS old_npu=old_npu new_npu=new_npu)
set(old_files old_npu.lib old_npu.dll libold_npu.so)
set(new_header models/new/flm/aie2p/new_npu.hpp)

# Every import library is there: nothing is pending.
check(linked ${devkit} LIBRARIES old_npu.lib new_npu.lib)
# A new engine before its swap commit: none of its three files is there.
check(new_engine ${devkit} LIBRARIES ${old_files} PENDING new_npu HEADERS ${new_header})
# Two at once, sorted, each with its own header.
check(both ${devkit} PENDING new_npu old_npu
    HEADERS ${new_header} models/old/flm/aie2p/old_npu.hpp)
# Missing for any other reason, the library is not pending, and the link fails without it:
# its DLL or Linux library is there without the import library (a swap commit brings all
# three, so the tree lost it),
check(dll_only ${devkit} LIBRARIES ${old_files} new_npu.dll MISSING new_npu)
check(so_only ${devkit} LIBRARIES ${old_files} libnew_npu.so MISSING new_npu)
check(lib_lost ${devkit} LIBRARIES ${old_files} new_npu.dll libnew_npu.so MISSING new_npu)
# engines.json does not list the engine,
check(not_listed ENGINES old_npu BUILDS old_npu=old_npu new_npu=new_npu LIBRARIES old_npu.lib
    MISSING new_npu)
# no detail/<engine>/CMakeLists.txt,
check(no_unit ENGINES old_npu new_npu BUILDS old_npu=old_npu LIBRARIES old_npu.lib
    MISSING new_npu)
# the unit builds another library (its comment names this one),
check(other_library ENGINES old_npu new_npu BUILDS old_npu=old_npu new_npu=new_npu_v2
    LIBRARIES old_npu.lib MISSING new_npu)
# builtin_backends.cpp includes no new_npu.hpp, the header the factory needs.
check(no_header NO_HEADER ${devkit} LIBRARIES old_npu.lib MISSING new_npu)

# This checkout's files, with no library at all: the engines they register are pending.
# None would mean builtin_backends.cpp, engines.json or the units' CMakeLists.txt no
# longer read as above, and a pull request's pending library would fail the link again.
file(REMOVE_RECURSE "${WORK_DIR}/no_libraries")
file(MAKE_DIRECTORY "${WORK_DIR}/no_libraries")
flm_engines_pending_swap(live BUILTIN_BACKENDS "${repo}/src/common/AutoModel/builtin_backends.cpp"
    DEVKIT "${repo}/flm-dev-kit/FLM_DLL" LIBRARIES "${WORK_DIR}/no_libraries")
if(NOT live_REGISTERED OR NOT live_PENDING)
    message(FATAL_ERROR "this checkout: no engine is pending without its library "
        "(registered: '${live_REGISTERED}'; missing: '${live_MISSING}')")
endif()
list(LENGTH live_REGISTERED registered)
list(LENGTH live_PENDING pending)
message(STATUS "engine_swap_pending: every case passed; this checkout registers ${registered} "
    "engines, ${pending} of them pending without their library")
