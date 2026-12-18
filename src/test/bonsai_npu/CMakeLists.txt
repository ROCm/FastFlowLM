# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

cmake_minimum_required(VERSION 3.22)
project(bonsai_npu VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_bonsai_npu
    test/bonsai_npu
    USE_AUTOMODEL
    USE_TOKENIZER
    USE_SAMPLER
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/model_backend.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_bonsai.cpp"
)

target_link_libraries(test_bonsai_npu PUBLIC
    bonsai_npu
    xrt_coreutil
)

# Add test target
add_custom_target(test_bonsai_npu_target
    DEPENDS test_bonsai_npu
    COMMENT "Building test_bonsai_npu executable"
)
