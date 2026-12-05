cmake_minimum_required(VERSION 3.22)
project(qwen4_moe_npu VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_qwen4_moe_npu
    test/qwen4_moe_npu
    USE_AUTOMODEL
    USE_TOKENIZER
    USE_SAMPLER
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/model_backend.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_qwen4_moe.cpp"
)

target_compile_definitions(test_qwen4_moe_npu PUBLIC __FLM_VERSION__="1.0.15")

target_link_libraries(test_qwen4_moe_npu PUBLIC
    qwen4_moe_npu
    xrt_coreutil
)

add_custom_target(test_qwen4_moe_npu_target
    DEPENDS test_qwen4_moe_npu
    COMMENT "Building test_qwen4_moe_npu executable"
)
