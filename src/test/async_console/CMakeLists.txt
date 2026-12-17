# async_console tests: no NPU, no XRT, no Boost, so this builds and runs on Linux CI as well as Windows.
#   cmake -S src/test/async_console -B build-async-console && cmake --build build-async-console && ctest --test-dir build-async-console
cmake_minimum_required(VERSION 3.22)
project(async_console_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_async_console test_async_console.cpp)
find_package(Threads REQUIRED)
target_link_libraries(test_async_console PRIVATE Threads::Threads)
target_include_directories(test_async_console PRIVATE "${FLM_SOURCE_DIR}/include")

enable_testing()
add_test(NAME test_async_console COMMAND test_async_console)
