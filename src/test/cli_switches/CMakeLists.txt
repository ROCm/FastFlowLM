# CLI switch tests: --think and --tools (on/off, and refused without --model-dir), --auto-model, --timestamps and
# its segment lines (runner/segment_printer.hpp, header only). Builds parse_options from
# utils/vm_args.hpp, which needs Boost program_options. Windows: point BOOST_ROOT at the Boost tree (C:/dev/boost_1_88_0,
# libraries in stage/lib). Linux: install libboost-program-options-dev.
cmake_minimum_required(VERSION 3.22)
project(cli_switches_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

if(WIN32 AND NOT BOOST_ROOT AND EXISTS "C:/dev/boost_1_88_0")
    set(BOOST_ROOT "C:/dev/boost_1_88_0")
endif()
if(WIN32 AND BOOST_ROOT AND NOT Boost_LIBRARY_DIR)
    set(Boost_LIBRARY_DIR "${BOOST_ROOT}/stage/lib")
endif()
find_package(Boost 1.66 REQUIRED COMPONENTS program_options)

add_executable(test_cli_switches test_cli_switches.cpp)
target_include_directories(test_cli_switches PRIVATE
    "${FLM_SOURCE_DIR}/include"
    "${Boost_INCLUDE_DIRS}")
target_link_libraries(test_cli_switches PRIVATE Boost::program_options)
if(MSVC)
    # Boost turns exceptions off (BOOST_NO_EXCEPTIONS) when MSVC is not told /EHsc, and then needs user-defined throw_exception
    target_compile_options(test_cli_switches PRIVATE /EHsc)
endif()
if(WIN32 AND BOOST_ROOT)
    # Same as src/CMakeLists.txt for the standalone Boost stage libs: static, linked by name, no auto-link.
    target_compile_definitions(test_cli_switches PRIVATE BOOST_ALL_NO_LIB BOOST_ALL_STATIC_LINK)
endif()

enable_testing()
add_test(NAME test_cli_switches COMMAND test_cli_switches)
