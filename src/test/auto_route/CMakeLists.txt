cmake_minimum_required(VERSION 3.22)
project(auto_route_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_auto_route
    test_auto_route.cpp
    "${FLM_SOURCE_DIR}/common/route/auto_route.cpp"
)
target_include_directories(test_auto_route PRIVATE
    "${FLM_SOURCE_DIR}/include"
)

enable_testing()
add_test(NAME test_auto_route COMMAND test_auto_route)
