cmake_minimum_required(VERSION 3.22)
project(sweep_next_edit VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_sweep_next_edit
    test/sweep_next_edit
    USE_AUTOMODEL
    USE_TOKENIZER
    USE_SAMPLER
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/model_backend.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_sweep_next_edit.cpp"
)

target_link_libraries(test_sweep_next_edit PUBLIC
    sweep_next_edit_npu
    xrt_coreutil
)

# Add test target
add_custom_target(test_sweep_next_edit_target
    DEPENDS test_sweep_next_edit
    COMMENT "Building test_sweep_next_edit executable"
)
