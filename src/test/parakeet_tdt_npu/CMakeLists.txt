cmake_minimum_required(VERSION 3.22)
project(parakeet_tdt_npu VERSION 1.0.0 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../CMakeLists.txt)
npu_test_setup()

add_npu_test(
    test_parakeet_tdt_npu
    test/parakeet_tdt_npu
    SOURCES
        "${CMAKE_SOURCE_DIR}/../../common/parakeet_tdt/modeling_parakeet_tdt.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/audio/audio_reader.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/audio/audio_decoder.cpp"
        "${CMAKE_SOURCE_DIR}/../../common/audio/audio_resampler.cpp"
)

if(MSVC)
    set_property(TARGET test_parakeet_tdt_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    set_property(TARGET test_parakeet_tdt_npu APPEND_STRING PROPERTY LINK_FLAGS " /NODEFAULTLIB:LIBCMT")
endif()

target_link_directories(test_parakeet_tdt_npu PUBLIC
    ${CMAKE_SOURCE_DIR}/../../external_libs
)

target_link_libraries(test_parakeet_tdt_npu PUBLIC
    parakeet_tdt_npu
    xrt_coreutil
    aiebu_static
    zlib
    libboost_program_options-vc143-mt-x64-1_88
)

add_custom_target(test_parakeet_tdt_npu_target
    DEPENDS test_parakeet_tdt_npu
    COMMENT "Building test_parakeet_tdt_npu executable"
)
