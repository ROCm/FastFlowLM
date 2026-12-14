# Whisper window fallback rules (whisper/window_record.hpp, header only): compression ratio, the sparse-segment
# trigger, openai-whisper's fallback and no-speech decisions, when a full window skips the rest of its audio, and
# how verbose_json finds a segment's window.
cmake_minimum_required(VERSION 3.22)
project(whisper_window_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_whisper_window test_whisper_window.cpp "${FLM_SOURCE_DIR}/include/lodepng/lodepng.cpp")
target_include_directories(test_whisper_window PRIVATE "${FLM_SOURCE_DIR}/include")

enable_testing()
add_test(NAME test_whisper_window COMMAND test_whisper_window)
