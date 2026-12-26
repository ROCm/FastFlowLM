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
endif()
adaptive_test(prompt text_prompt.cpp)
adaptive_test(request request.cpp)
adaptive_test(attention attention.cpp)
adaptive_test(load load_check.cpp)
adaptive_test(placement placement.cpp)
adaptive_test(reads reads.cpp)
adaptive_test(sequence sequence.cpp)
adaptive_test(benchmark benchmark.cpp)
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
        # A HIP SDK or, in CI, stubs/. Neither is linked: these tests replace every device call.
        adaptive_test(executor executor.cpp)
        target_sources(test_adaptive_moe_executor PRIVATE hip_stub_check.cpp)
        set(transfer_tests test_adaptive_moe_executor)
        if(WIN32)
            adaptive_test(generation generation.cpp)
            target_include_directories(test_adaptive_moe_generation BEFORE PRIVATE
                "${CMAKE_CURRENT_LIST_DIR}/../model_frontend/stubs")
            target_link_libraries(test_adaptive_moe_generation PRIVATE adaptive_sampler)
            list(APPEND transfer_tests test_adaptive_moe_generation)
            add_executable(dump_adaptive_kernels dump_kernels.cpp)
            target_compile_features(dump_adaptive_kernels PRIVATE cxx_std_20)
            target_include_directories(dump_adaptive_kernels PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
            set(kernel_inc "${CMAKE_CURRENT_BINARY_DIR}/adaptive_kernels.inc")
            add_custom_command(OUTPUT "${kernel_inc}"
                COMMAND dump_adaptive_kernels "${kernel_inc}"
                DEPENDS dump_adaptive_kernels VERBATIM)
            adaptive_test(kernels kernels.cpp)
            set_tests_properties(adaptive_moe_kernels PROPERTIES TIMEOUT 90)
            target_sources(test_adaptive_moe_kernels PRIVATE "${kernel_inc}")
            target_include_directories(test_adaptive_moe_kernels PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
            target_compile_definitions(test_adaptive_moe_kernels PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
            list(APPEND transfer_tests test_adaptive_moe_kernels)
            # Fake DLLs with the real file names. No device and no real runtime.
            set(fake_runtime "${CMAKE_CURRENT_BINARY_DIR}/fake-runtime")
            foreach(part IN ITEMS hip ep rtc)
                add_library(fake_${part} SHARED fake_runtime.cpp)
                target_compile_features(fake_${part} PRIVATE cxx_std_20)
                target_include_directories(fake_${part} SYSTEM PRIVATE "${FLM_HIP_INCLUDE_DIR}" "${FLM_HIPEP_INCLUDE_DIR}")
                set_target_properties(fake_${part} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON
                    RUNTIME_OUTPUT_DIRECTORY "${fake_runtime}/${part}$<0:>")
            endforeach()
            set_target_properties(fake_hip PROPERTIES OUTPUT_NAME amdhip64_7)
            target_compile_definitions(fake_hip PRIVATE FLM_FAKE_HIP __HIP_PLATFORM_AMD__ _CRT_SECURE_NO_WARNINGS)
            set_target_properties(fake_rtc PROPERTIES OUTPUT_NAME hiprtc0702 RUNTIME_OUTPUT_DIRECTORY "${fake_runtime}/hip$<0:>")
            target_compile_definitions(fake_rtc PRIVATE FLM_FAKE_RTC __HIP_PLATFORM_AMD__ _CRT_SECURE_NO_WARNINGS)
            set_target_properties(fake_ep PROPERTIES OUTPUT_NAME hipep_backend)
            target_compile_definitions(fake_ep PRIVATE HIPEP_BACKEND_BUILD)
            # The session only checks that these two exist.
            file(WRITE "${fake_runtime}/hip/hipblaslt.dll" "not a library")
            file(WRITE "${fake_runtime}/ep/custom_kernels_gfx1150.dll" "not a library")
            adaptive_test(session session.cpp)
            add_dependencies(test_adaptive_moe_session fake_hip fake_ep fake_rtc)
            target_compile_definitions(test_adaptive_moe_session PRIVATE
                WIN32_LEAN_AND_MEAN NOMINMAX FLM_FAKE_RUNTIME_DIR="${fake_runtime}")
            target_include_directories(test_adaptive_moe_session BEFORE PRIVATE
                "${CMAKE_CURRENT_LIST_DIR}/../model_frontend/stubs")
            list(APPEND transfer_tests test_adaptive_moe_session)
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
    adaptive_test(indexer indexer.cpp)
    target_include_directories(test_adaptive_moe_indexer PRIVATE "${FLM_HIPEP_INCLUDE_DIR}")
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
