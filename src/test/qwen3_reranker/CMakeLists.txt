cmake_minimum_required(VERSION 3.22)
project(qwen3_reranker VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_qwen3_reranker
    test/qwen3_reranker
    USE_AUTOMODEL
    USE_TOKENIZER
    USE_SAMPLER
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/model_backend.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_qwen3_reranker.cpp"
)

target_link_libraries(test_qwen3_reranker PUBLIC
    qwen3_rerank_npu
    xrt_coreutil
)

# Add test target
add_custom_target(test_qwen3_reranker_target
    DEPENDS test_qwen3_reranker
    COMMENT "Building test_qwen3_reranker executable"
)
