cmake_minimum_required(VERSION 3.22)
project(adaptive_moe_tests LANGUAGES CXX)

enable_testing()
function(adaptive_test name source)
    add_executable(test_adaptive_moe_${name} ${source})
    target_compile_features(test_adaptive_moe_${name} PRIVATE cxx_std_20)
    target_include_directories(test_adaptive_moe_${name} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
    add_test(NAME adaptive_moe_${name} COMMAND test_adaptive_moe_${name})
endfunction()

adaptive_test(package package.cpp)
adaptive_test(directory directory.cpp)
target_include_directories(test_adaptive_moe_directory PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../pull")
adaptive_test(assets assets.cpp)
if(WIN32)
    target_include_directories(test_adaptive_moe_assets PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../pull")
    target_compile_definitions(test_adaptive_moe_assets PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
    adaptive_test(host_room host_room.cpp)
    target_compile_definitions(test_adaptive_moe_host_room PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
endif()
adaptive_test(prompt text_prompt.cpp)
adaptive_test(request request.cpp)
adaptive_test(attention attention.cpp)
adaptive_test(admission admission.cpp)
adaptive_test(placement placement.cpp)
adaptive_test(reads reads.cpp)
adaptive_test(sequence sequence.cpp)
adaptive_test(state state.cpp)
adaptive_test(ir routed_ir.cpp)
adaptive_test(readout readout.cpp)
adaptive_test(backend backend.cpp)
# As in test/sampler, only the runtime header is stubbed; use the real sampler.
add_library(adaptive_sampler STATIC ../../common/modules/sampler.cpp)
target_compile_features(adaptive_sampler PUBLIC cxx_std_20)
target_include_directories(adaptive_sampler PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/../model_frontend/stubs" "${CMAKE_CURRENT_LIST_DIR}/../../include")
if(WIN32)
    target_compile_definitions(adaptive_sampler PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX)
endif()
foreach(target IN ITEMS test_adaptive_moe_readout test_adaptive_moe_backend)
    target_include_directories(${target} BEFORE PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../model_frontend/stubs")
    target_link_libraries(${target} PRIVATE adaptive_sampler)
endforeach()

# Separate Windows fixture. The driver checks the executable's imports before
# running it with two temporary one-byte shards and pinned text. Never use a
# model directory or unconditionally add this executable to CTest.
if(WIN32 AND FLM_ADAPTIVE_TEXT_BUILD)
    set(src "${CMAKE_CURRENT_LIST_DIR}/../..")
    set(tok "${FLM_ADAPTIVE_TEXT_BUILD}/tokenizers-cpp")
    add_library(flm_xgrammar STATIC IMPORTED)
    set_target_properties(flm_xgrammar PROPERTIES
        IMPORTED_LOCATION "${FLM_ADAPTIVE_TEXT_BUILD}/flm_xgrammar.lib")
    include("${src}/common/chat/chat_sources.cmake")
    add_executable(test_adaptive_moe_frontend EXCLUDE_FROM_ALL
        frontend.cpp
        "${src}/common/AutoModel/automodel.cpp"
        "${src}/common/AutoModel/model_backend.cpp"
        "${src}/common/AutoModel/model_frontend.cpp"
        "${src}/common/AutoModel/model_extension_backend.cpp"
        "${src}/common/AutoModel/model_extension_frontend.cpp"
        "${src}/common/AutoEmbeddingModel/model_extension_embedding.cpp"
        "${src}/common/tokenizer/tokenizer.cpp"
        "${src}/common/prefix_slot_cache.cpp"
        "${src}/common/utils.cpp"
        ${FLM_CHAT_SOURCES})
    target_include_directories(test_adaptive_moe_frontend BEFORE PRIVATE
        "${src}/test/model_frontend/stubs" "${src}/include" "${src}/pull" "${src}/server"
        "${src}/../third_party/tokenizers-cpp/include"
        "${src}/../third_party/xgrammar/include"
        "${src}/../third_party/xgrammar/3rdparty/picojson"
        "${src}/../third_party/xgrammar/3rdparty/dlpack/include")
    target_compile_definitions(test_adaptive_moe_frontend PRIVATE
        FLM_CORELIB_TESTING FLM_ENABLE_ADAPTIVE_MOE XGRAMMAR_ENABLE_CPPTRACE=0
        CMAKE_INSTALL_PREFIX="${CMAKE_CURRENT_BINARY_DIR}/missing-assets"
        CMAKE_XCLBIN_PREFIX="${CMAKE_CURRENT_BINARY_DIR}/missing-assets")
    target_compile_options(test_adaptive_moe_frontend PRIVATE /utf-8 /bigobj)
    target_link_libraries(test_adaptive_moe_frontend PRIVATE adaptive_sampler flm_xgrammar
        "${tok}/tokenizers_cpp.lib" "${tok}/tokenizers_c.lib"
        "${tok}/sentencepiece/src/sentencepiece.lib"
        ntdll wsock32 ws2_32 bcrypt iphlpapi userenv psapi synchronization advapi32 ole32 shell32)
endif()

# Check the real split descriptions without linking or opening any runtime.
if(FLM_HIPEP_INCLUDE_DIR)
    if(FLM_HIP_INCLUDE_DIR)
        adaptive_test(executor executor.cpp)
        set(transfer_tests test_adaptive_moe_executor)
        if(WIN32)
            adaptive_test(generation generation.cpp)
            target_include_directories(test_adaptive_moe_generation BEFORE PRIVATE
                "${CMAKE_CURRENT_LIST_DIR}/../model_frontend/stubs")
            target_link_libraries(test_adaptive_moe_generation PRIVATE adaptive_sampler)
            list(APPEND transfer_tests test_adaptive_moe_generation)
        endif()
        foreach(target IN LISTS transfer_tests)
            target_include_directories(${target} PRIVATE "${FLM_HIPEP_INCLUDE_DIR}" "${CMAKE_CURRENT_LIST_DIR}/../../pull")
            target_include_directories(${target} SYSTEM PRIVATE "${FLM_HIP_INCLUDE_DIR}")
            target_compile_definitions(${target} PRIVATE __HIP_PLATFORM_AMD__)
        endforeach()
    endif()
    adaptive_test(program program.cpp)
    target_include_directories(test_adaptive_moe_program PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
    adaptive_test(weights weights.cpp)
    target_include_directories(test_adaptive_moe_weights PRIVATE
        "${FLM_HIPEP_INCLUDE_DIR}" "${CMAKE_CURRENT_LIST_DIR}/../../pull")
    adaptive_test(decoder decoder.cpp)
    target_include_directories(test_adaptive_moe_decoder PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
    adaptive_test(mixer mixer.cpp)
    target_include_directories(test_adaptive_moe_mixer PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
    adaptive_test(recurrent recurrent.cpp)
    target_include_directories(test_adaptive_moe_recurrent PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
    adaptive_test(ple ple.cpp)
    target_include_directories(test_adaptive_moe_ple PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
    foreach(target IN ITEMS test_adaptive_moe_ir test_adaptive_moe_attention test_adaptive_moe_state)
        target_include_directories(${target} PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
        target_compile_definitions(${target} PRIVATE FLM_TEST_HIPEP_DESCRIPTORS)
    endforeach()
endif()
