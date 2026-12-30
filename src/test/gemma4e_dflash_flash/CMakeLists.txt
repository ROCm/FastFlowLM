cmake_minimum_required(VERSION 3.22)
project(gemma4e_dflash_flash VERSION 1.0.0 LANGUAGES CXX)

# Find and enable OpenMP for multi-threading
# Before npu_test_setup() sets CMAKE_GENERATOR_PLATFORM: FindOpenMP's try_compile passes it on, and Ninja rejects it.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found - enabling multi-threading support for test")
else()
    message(WARNING "OpenMP not found - some optimizations will run single-threaded")
endif()

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_gemma4e_dflash_flash
    test/gemma4e_dflash_flash
    USE_AUTOMODEL
    USE_TOKENIZER
    USE_SAMPLER
    USE_AVX512
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_gemma4e.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_gemma4e_dflash.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_gemma4e_image.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/AutoModel/modeling_gemma4e_audio.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/image_process_utils/imageproc.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/image_process_utils/imageprocAVX512.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/image/image_reader.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/audio/audio_reader.cpp"       
        "${CMAKE_SOURCE_DIR}/../../common/audio_process_utils/audioproc.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/audio_process_utils/audioprocAVX512.cpp"
)

target_compile_definitions(test_gemma4e_dflash_flash PUBLIC
    USEAVX512=1
    __FLM_VERSION__="0.9.39"
)

# Add OpenMP compiler flags if available
if(OpenMP_CXX_FOUND)
    target_compile_options(test_gemma4e_dflash_flash PUBLIC
        $<$<CXX_COMPILER_ID:MSVC>:/openmp>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fopenmp>
    )
endif()
target_link_directories(test_gemma4e_dflash_flash PUBLIC
    ${CMAKE_SOURCE_DIR}/../../external_libs
)

target_link_libraries(test_gemma4e_dflash_flash PUBLIC
    gemma4e_dflash_flash
    # modeling_gemma4e.cpp serves every Gemma4e wrapper, so all three engines must be linked.
    gemma4e_npu
    gemma4e_flash
    xrt_coreutil
    zlib
)

# Link OpenMP if available
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_gemma4e_dflash_flash PUBLIC OpenMP::OpenMP_CXX)
endif()

# Add test target
add_custom_target(test_gemma4e_dflash_flash_target
    DEPENDS test_gemma4e_dflash_flash
    COMMENT "Building test_gemma4e_dflash_flash executable"
)

