cmake_minimum_required(VERSION 3.22)
project(model_residency LANGUAGES CXX)
add_executable(test_model_residency test_model_residency.cpp)
target_compile_features(test_model_residency PRIVATE cxx_std_20)
target_include_directories(test_model_residency PRIVATE ../../include)

# `flm serve <model> <second_model>` against the shipped catalog: header-only checks plus the backend selection rules.
add_executable(test_dual_serve test_dual_serve.cpp ../../common/AutoModel/model_backend.cpp)
target_compile_features(test_dual_serve PRIVATE cxx_std_20)
target_include_directories(test_dual_serve PRIVATE ../model_frontend/stubs ../../include)
target_compile_definitions(test_dual_serve PRIVATE
    FLM_TEST_MODEL_LIST_PATH="${CMAKE_CURRENT_LIST_DIR}/../../model_list.json")
if(WIN32)
    target_compile_definitions(test_dual_serve PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
endif()

enable_testing()
add_test(NAME test_model_residency COMMAND test_model_residency)
add_test(NAME test_dual_serve COMMAND test_dual_serve)
