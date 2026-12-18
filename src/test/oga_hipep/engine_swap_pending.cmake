# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# flm_engines_pending_swap(<prefix> BUILTIN_BACKENDS <file> DEVKIT <dir> LIBRARIES <dir>)
#
# The NPU engines builtin_backends.cpp registers (RegisterFlm<engine>, outside // comments)
# whose import library <engine>.lib is not in LIBRARIES (src/lib/xrt), and which of them are
# pending their dev-kit swap. A pull request that adds an engine has no library for it until
# its swap commit (flm-dev-kit/AGENTS.md, "Prebuilt binaries"). An engine counts as pending
# only where devkit_check.py --pending-ok lists its library as pending too: engines.json in
# DEVKIT (flm-dev-kit/FLM_DLL) lists the engine, and its detail/<engine>/CMakeLists.txt
# builds the library of that name. LIBRARIES must also have none of the library's files: a
# library ships all three of <engine>.lib, <engine>.dll and lib<engine>.so (devkit_check.py
# rule 7), and its swap commit brings them together (devkit_swap.py verify takes no half
# swap). A DLL or Linux library without its import library is a tree that lost a file, not
# one waiting for its swap. builtin_backends.cpp must also include <engine>.hpp, which
# declares the type engine_swap_pending.hpp specializes the factory for.
#
# Sets, in the caller's scope:
#   <prefix>_REGISTERED  every engine builtin_backends.cpp registers, sorted
#   <prefix>_PENDING     the engines pending their swap, sorted
#   <prefix>_HEADERS     the header builtin_backends.cpp includes for each of them, in order
#   <prefix>_MISSING     the other engines whose import library LIBRARIES lacks
function(flm_engines_pending_swap prefix)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "BUILTIN_BACKENDS;DEVKIT;LIBRARIES" "")
    file(READ "${arg_BUILTIN_BACKENDS}" source)
    string(REGEX REPLACE "//[^\n]*" "" code "${source}")
    string(REGEX MATCHALL "RegisterFlm<[A-Za-z_][A-Za-z0-9_]*>" registrations "${code}")
    string(REGEX MATCHALL "#[ \t]*include[ \t]*\"[^\"\n]*\"" includes "${code}")
    set(registered "")
    foreach(registration IN LISTS registrations)
        string(REGEX REPLACE "^RegisterFlm<(.*)>$" "\\1" engine "${registration}")
        list(APPEND registered "${engine}")
    endforeach()
    list(REMOVE_DUPLICATES registered)
    list(SORT registered)

    set(engines_json "{}")
    if(EXISTS "${arg_DEVKIT}/engines.json")
        file(READ "${arg_DEVKIT}/engines.json" engines_json)
    endif()
    set(pending "")
    set(headers "")
    set(missing "")
    foreach(engine IN LISTS registered)
        if(EXISTS "${arg_LIBRARIES}/${engine}.lib")
            continue()
        endif()
        # A swap commit brings all three files: a DLL or Linux library alone means a lost file.
        if(EXISTS "${arg_LIBRARIES}/${engine}.dll" OR EXISTS "${arg_LIBRARIES}/lib${engine}.so")
            list(APPEND missing "${engine}")
            continue()
        endif()
        set(builds FALSE)
        string(JSON entry ERROR_VARIABLE not_listed GET "${engines_json}" engines "${engine}")
        if(NOT not_listed AND EXISTS "${arg_DEVKIT}/detail/${engine}/CMakeLists.txt")
            file(READ "${arg_DEVKIT}/detail/${engine}/CMakeLists.txt" unit)
            string(REGEX REPLACE "#[^\n]*" "" unit "${unit}")
            if(unit MATCHES "add_library[ \t\r\n]*\\([ \t\r\n]*${engine}[ \t\r\n]+SHARED")
                set(builds TRUE)
            endif()
        endif()
        set(header "")
        foreach(directive IN LISTS includes)
            if(directive MATCHES "\"(([^\"]*/)?${engine}\\.hpp)\"$")
                set(header "${CMAKE_MATCH_1}")
            endif()
        endforeach()
        if(builds AND header)
            list(APPEND pending "${engine}")
            list(APPEND headers "${header}")
        else()
            list(APPEND missing "${engine}")
        endif()
    endforeach()
    set(${prefix}_REGISTERED "${registered}" PARENT_SCOPE)
    set(${prefix}_PENDING "${pending}" PARENT_SCOPE)
    set(${prefix}_HEADERS "${headers}" PARENT_SCOPE)
    set(${prefix}_MISSING "${missing}" PARENT_SCOPE)
endfunction()
