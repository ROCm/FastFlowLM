cmake_minimum_required(VERSION 3.22)
project(tool_image_capability_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(test_tool_image_capability test_tool_image_capability.cpp)
target_include_directories(test_tool_image_capability PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")

enable_testing()
add_test(NAME test_tool_image_capability COMMAND test_tool_image_capability)
