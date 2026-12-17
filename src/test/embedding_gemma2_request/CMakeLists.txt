# EmbeddingGemma 2 request handling (modeling_embedding_gemma2.cpp): task prefixes, the token limit, image and audio
# preprocessing and the spans, against a stand-in engine. No NPU, no XRT and no weights.
#   cmake -S src/test/embedding_gemma2_request -B build-eg2 && cmake --build build-eg2 && ctest --test-dir build-eg2
cmake_minimum_required(VERSION 3.22)
project(embedding_gemma2_request_tests LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")
include("${FLM_SOURCE_DIR}/cmake/FlmImageCodecs.cmake")
include("${FLM_SOURCE_DIR}/cmake/FlmAudioCodecs.cmake")

set(_avx512 "${FLM_SOURCE_DIR}/common/image_process_utils/imageprocAVX512.cpp"
            "${FLM_SOURCE_DIR}/common/audio_process_utils/audioprocAVX512.cpp")
if(WIN32)
    set_source_files_properties(${_avx512} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
    set_source_files_properties(${_avx512} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512vl;-mavx512bw;-mfma")
endif()

add_executable(test_embedding_gemma2_request
    test_embedding_gemma2_request.cpp
    "${FLM_SOURCE_DIR}/common/AutoEmbeddingModel/modeling_embedding_gemma2.cpp"
    "${FLM_SOURCE_DIR}/common/image/image_reader.cpp"
    "${FLM_SOURCE_DIR}/common/image_process_utils/imageproc.cpp"
    "${FLM_SOURCE_DIR}/common/audio/audio_reader.cpp"
    "${FLM_SOURCE_DIR}/common/audio/audio_decoder.cpp"
    "${FLM_SOURCE_DIR}/common/audio/audio_resampler.cpp"
    "${FLM_SOURCE_DIR}/common/audio_process_utils/audioproc.cpp"
    ${_avx512})
# the model_frontend stubs stand in for the device runtime and the xclbin manager
target_include_directories(test_embedding_gemma2_request PRIVATE
    "${FLM_SOURCE_DIR}/test/model_frontend/stubs"
    "${FLM_SOURCE_DIR}/include")
if(WIN32)
    target_compile_definitions(test_embedding_gemma2_request PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES)
endif()
target_link_libraries(test_embedding_gemma2_request PRIVATE flm_image_codecs flm_audio_codecs)

enable_testing()
add_test(NAME test_embedding_gemma2_request COMMAND test_embedding_gemma2_request)
