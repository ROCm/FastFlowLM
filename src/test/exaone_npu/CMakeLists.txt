# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

cmake_minimum_required(VERSION 3.22)
project(exaone VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_exaone_npu
    test/exaone_npu
    USE_AUTOMODEL
    USE_TOKENIZER
    USE_SAMPLER
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/model_backend.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_exaone.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/prefix_slot_cache.cpp"
)

# Configure runtime linking to support both static Boost and dynamic tokenizers_cpp
if(MSVC)
    # Use dynamic runtime to match tokenizers_cpp library
    set_property(TARGET test_exaone_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    set_property(TARGET test_exaone_npu APPEND_STRING PROPERTY LINK_FLAGS " /NODEFAULTLIB:LIBCMT")
endif()

target_link_libraries(test_exaone_npu PUBLIC
    exaone_npu
    xrt_coreutil
    aiebu_static
    libboost_program_options-vc143-mt-x64-1_88
)

# Add test target
add_custom_target(test_exaone_npu_target
    DEPENDS test_exaone_npu
    COMMENT "Building test_exaone_npu executable"
)
