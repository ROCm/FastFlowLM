# `flm list --check-updates` and `flm pull <tag> --update` for oga-hipep models: which
# newer files of a Hugging Face repo are offered (they differ, and their
# runtime_compatibility.json asks for no newer hip-ep than this FastFlowLM runs) and how
# they replace the installed ones. The Hub and the downloads are fakes: no network, no GPU,
# so this builds and runs on Linux CI.
cmake_minimum_required(VERSION 3.22)
project(model_update_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_model_update
    test_model_update.cpp
    "${FLM_SOURCE_DIR}/pull/model_update.cpp")
target_include_directories(test_model_update PRIVATE
    "${FLM_SOURCE_DIR}/include"
    "${FLM_SOURCE_DIR}/pull")

enable_testing()
add_test(NAME test_model_update COMMAND test_model_update)
