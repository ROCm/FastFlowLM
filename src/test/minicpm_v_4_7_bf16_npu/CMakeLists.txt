cmake_minimum_required(VERSION 3.22)
project(minicpm_v_4_7_bf16_npu VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_minicpm_v_4_7_bf16_npu
    test/minicpm_v_4_7_bf16_npu
    USE_AUTOMODEL
    USE_TOKENIZER
    USE_SAMPLER
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/model_backend.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_minicpm_v_bf16.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_minicpm_v_bf16_image.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/image/image_reader.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/image_process_utils/imageproc.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/image_process_utils/imageprocAVX512.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/prefix_slot_cache.cpp"
)

target_link_libraries(test_minicpm_v_4_7_bf16_npu PUBLIC
    minicpm_v_4_7_bf16_npu
    xrt_coreutil
)

# Add test target
add_custom_target(test_minicpm_v_4_7_bf16_npu_target
    DEPENDS test_minicpm_v_4_7_bf16_npu
    COMMENT "Building test_minicpm_v_4_7_bf16_npu executable"
)
