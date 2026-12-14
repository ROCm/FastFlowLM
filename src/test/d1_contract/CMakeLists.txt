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

# The System One contract (prompts, sequences, slots, answers) of the package's runner and api:
#   test_d1_contract <build>/fixtures/contract.json, extracted from fixtures/contract.tar.gz (d1-Omni-2B), and
#   <build>/fixtures/d1-2b/contract.json from fixtures/contract_d1-2b.tar.gz (d1-2B), and
#   <build>/fixtures/d1-3b/contract.json from fixtures/contract_d1-3b.tar.gz (d1-3B, tree attention)
add_executable(test_d1_contract test_d1_contract.cpp ${FLM_D1_TEXT_SOURCES}
               "${FLM_SOURCE_DIR}/common/decision/py_json.cpp"
               "${FLM_SOURCE_DIR}/common/decision/d1_contract.cpp")
target_include_directories(test_d1_contract PRIVATE "${FLM_SOURCE_DIR}/include")
file(ARCHIVE_EXTRACT INPUT "${CMAKE_CURRENT_LIST_DIR}/fixtures/contract.tar.gz"
     DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
file(ARCHIVE_EXTRACT INPUT "${CMAKE_CURRENT_LIST_DIR}/fixtures/contract_d1-2b.tar.gz"
     DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/fixtures/d1-2b")
file(ARCHIVE_EXTRACT INPUT "${CMAKE_CURRENT_LIST_DIR}/fixtures/contract_d1-3b.tar.gz"
     DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/fixtures/d1-3b")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/fixtures/contract.tar.gz"
             "${CMAKE_CURRENT_LIST_DIR}/fixtures/contract_d1-2b.tar.gz"
             "${CMAKE_CURRENT_LIST_DIR}/fixtures/contract_d1-3b.tar.gz")

# The d1-omni contract (prompts, marker positions, answers) of the d1-omni-600M package:
#   test_d1o_contract <build>/fixtures/d1o_contract.json, extracted from fixtures/d1o_contract.tar.gz
add_executable(test_d1o_contract test_d1o_contract.cpp ${FLM_D1_TEXT_SOURCES}
               "${FLM_SOURCE_DIR}/common/decision/py_json.cpp"
               "${FLM_SOURCE_DIR}/common/decision/d1_contract.cpp"
               "${FLM_SOURCE_DIR}/common/decision/d1o_contract.cpp")
target_include_directories(test_d1o_contract PRIVATE "${FLM_SOURCE_DIR}/include")
file(ARCHIVE_EXTRACT INPUT "${CMAKE_CURRENT_LIST_DIR}/fixtures/d1o_contract.tar.gz"
     DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/fixtures/d1o_contract.tar.gz")

enable_testing()
add_test(NAME test_d1_text
         COMMAND test_d1_text "${CMAKE_CURRENT_LIST_DIR}/fixtures/text.jsonl")
add_test(NAME test_d1_contract
         COMMAND test_d1_contract "${CMAKE_CURRENT_BINARY_DIR}/fixtures/contract.json")
add_test(NAME test_d1_contract_d1-2b
         COMMAND test_d1_contract "${CMAKE_CURRENT_BINARY_DIR}/fixtures/d1-2b/contract.json")
add_test(NAME test_d1_contract_d1-3b
         COMMAND test_d1_contract "${CMAKE_CURRENT_BINARY_DIR}/fixtures/d1-3b/contract.json")
add_test(NAME test_d1o_contract
         COMMAND test_d1o_contract "${CMAKE_CURRENT_BINARY_DIR}/fixtures/d1o_contract.json")
