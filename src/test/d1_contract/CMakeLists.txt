# d1 contract tests: no NPU, no XRT, so this builds and runs on Linux CI as well as Windows.
#   cmake -S src/test/d1_contract -B build-d1c && cmake --build build-d1c && ctest --test-dir build-d1c
cmake_minimum_required(VERSION 3.22)
project(d1_contract_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")
set(FLM_D1_TEXT_SOURCES
    "${FLM_SOURCE_DIR}/common/decision/d1_text.cpp"
    "${FLM_SOURCE_DIR}/common/decision/d1_parsing.cpp")

# str and `re` semantics of Python 3.12 and parsing.py:  test_d1_text <fixtures>/text.jsonl
add_executable(test_d1_text test_d1_text.cpp ${FLM_D1_TEXT_SOURCES})
target_include_directories(test_d1_text PRIVATE "${FLM_SOURCE_DIR}/include")

enable_testing()
add_test(NAME test_d1_text
         COMMAND test_d1_text "${CMAKE_CURRENT_LIST_DIR}/fixtures/text.jsonl")
