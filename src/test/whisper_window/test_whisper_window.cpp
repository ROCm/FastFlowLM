/// \file test_whisper_window.cpp
/// \brief Whisper's per-window fallback rules and the verbose_json window lookup (whisper/window_record.hpp)
#include "whisper/window_record.hpp"
#include "../phi4_core/test_support.hpp"

#include <string>
#include <vector>

namespace {

using whisper_window::Record;
using whisper_window::Segment;

void test_compression_ratio_flags_a_loop() {
    std::string loop;
    for (int i = 0; i < 40; i++) {
        loop += " I'm going to go to the store.";
    }
    TEST_REQUIRE(whisper_window::compression_ratio(loop) > whisper_window::kCompressionRatioLimit);
    const std::string sentence = " A well-rounded athlete, the tiger can climb, though not well, swim, leap great distances,"
                                 " and pull with five times the force of a strong human.";
    const float ratio = whisper_window::compression_ratio(sentence);
    TEST_REQUIRE(ratio > 0.0f && ratio < whisper_window::kCompressionRatioLimit);
}

void test_compression_ratio_of_no_text_is_zero() {
    TEST_REQUIRE(whisper_window::compression_ratio("") == 0.0f);
    TEST_REQUIRE(whisper_window::compression_ratio(" \t\n ") == 0.0f);
    TEST_REQUIRE(whisper_window::compression_ratio("  Hello there.  ") == whisper_window::compression_ratio("Hello there."));
}

void test_sparse_segment_is_a_long_segment_with_little_text() {
    TEST_REQUIRE(whisper_window::has_sparse_segment({0.0, -1.0, 28.92}, {"", " Park.", ""}));
    TEST_REQUIRE(!whisper_window::has_sparse_segment({0.0, -1.0, 9.0},
                                                     {"", " Romanticism had a large element of cultural determinism.", ""}));
    TEST_REQUIRE(!whisper_window::has_sparse_segment({0.0, -1.0, 7.9}, {"", " Hi.", ""}));
    TEST_REQUIRE(!whisper_window::has_sparse_segment({0.0, -1.0, 20.0}, {"", "   ", ""}));
    TEST_REQUIRE(!whisper_window::has_sparse_segment({0.0, -1.0}, {"", " Park."}));
}

void test_sparse_segment_starts_at_the_timestamp_before_its_text() {
    const std::vector<double> seconds = {0.0, -1.0, 2.0, 2.0, -1.0, 12.0};
    TEST_REQUIRE(whisper_window::has_sparse_segment(seconds, {"", " Yes.", "", "", " Park.", ""}));
    const std::vector<double> late = {0.0, -1.0, 2.0, 6.0, -1.0, 12.0};
    TEST_REQUIRE(!whisper_window::has_sparse_segment(late, {"", " Yes.", "", "", " Park.", ""}));
}

void test_fallback_follows_openai_whisper() {
    TEST_REQUIRE(!whisper_window::needs_fallback(1.5f, -0.3f, 0.1f, false));
    TEST_REQUIRE(whisper_window::needs_fallback(2.5f, -0.3f, 0.1f, false));
    TEST_REQUIRE(whisper_window::needs_fallback(1.5f, -1.2f, 0.1f, false));
    TEST_REQUIRE(whisper_window::needs_fallback(1.5f, -0.3f, 0.1f, true));
    TEST_REQUIRE(!whisper_window::needs_fallback(2.5f, -1.2f, 0.7f, true));
    TEST_REQUIRE(whisper_window::needs_fallback(2.5f, -0.9f, 0.7f, false));
}

void test_silence_needs_both_numbers() {
    TEST_REQUIRE(whisper_window::is_silent(-1.0f, 0.7f));
    TEST_REQUIRE(!whisper_window::is_silent(-0.9f, 0.7f));
    TEST_REQUIRE(!whisper_window::is_silent(-2.0f, 0.5f));
}

void test_a_segment_takes_its_window_numbers_and_tokens() {
    Record first;
    first.start = 0.0;
    first.temperature = 0.0f;
    first.segments = {Segment{0.0, 9.0, {50365, 10141, 50815}}, Segment{11.76, 14.36, {50953, 467, 51083}}};
    Record silent;
    silent.start = 28.76;
    silent.skipped = true;
    Record retried;
    retried.start = 58.76;
    retried.temperature = 0.2f;
    retried.segments = {Segment{58.76, 60.0, {50365, 3987, 50427}}};
    const std::vector<Record> windows = {first, silent, retried};

    TEST_REQUIRE(whisper_window::window_at(windows, 11.76) == &windows[0]);
    TEST_REQUIRE(whisper_window::window_at(windows, 40.0) == &windows[0]);
    TEST_REQUIRE(whisper_window::window_at(windows, 58.76) == &windows[2]);
    TEST_REQUIRE(whisper_window::segment_tokens(windows[0], 11.76) == std::vector<int>({50953, 467, 51083}));
    TEST_REQUIRE(whisper_window::segment_tokens(windows[0], 12.0).empty());
    TEST_REQUIRE(whisper_window::window_at({}, 3.0) == nullptr);
}

void test_quiet_audio_is_below_minus_72_dbfs() {
    const std::vector<float> zeros(480000, 0.0f);
    TEST_REQUIRE(whisper_window::is_quiet(zeros.data(), zeros.size()));
    TEST_REQUIRE(whisper_window::is_quiet(zeros.data(), 0));
    std::vector<float> dither(1000, 3.0f / 32768.0f);
    dither[500] = -7.0f / 32768.0f;
    TEST_REQUIRE(whisper_window::is_quiet(dither.data(), dither.size()));
    std::vector<float> click = zeros;
    click[479999] = -8.0f / 32768.0f;
    TEST_REQUIRE(!whisper_window::is_quiet(click.data(), click.size()));
    const std::vector<float> quiet_speech(1000, 0.001f);
    TEST_REQUIRE(!whisper_window::is_quiet(quiet_speech.data(), quiet_speech.size()));
}

void test_rest_of_window_is_skipped_only_when_long_and_quiet() {
    const int rate = 16000;
    const std::vector<float> zeros(480000, 0.0f);
    TEST_REQUIRE(whisper_window::skip_rest_of_window(zeros.data(), 472000, rate));
    TEST_REQUIRE(whisper_window::skip_rest_of_window(zeros.data(), 5 * rate, rate));
    TEST_REQUIRE(!whisper_window::skip_rest_of_window(zeros.data(), 5 * rate - 1, rate));
    TEST_REQUIRE(!whisper_window::skip_rest_of_window(zeros.data(), rate, rate));
    TEST_REQUIRE(!whisper_window::skip_rest_of_window(zeros.data(), 0, rate));
    std::vector<float> word_at_the_end = zeros;
    word_at_the_end[471000] = 0.05f;
    TEST_REQUIRE(!whisper_window::skip_rest_of_window(word_at_the_end.data(), 472000, rate));
}

void test_annotation_only_text_counts_as_no_text() {
    TEST_REQUIRE(whisper_window::is_annotation_only(""));
    TEST_REQUIRE(whisper_window::is_annotation_only("  "));
    TEST_REQUIRE(whisper_window::is_annotation_only("["));
    TEST_REQUIRE(whisper_window::is_annotation_only(" [audio from video]"));
    TEST_REQUIRE(whisper_window::is_annotation_only(" (music) [BLANK_AUDIO] "));
    TEST_REQUIRE(whisper_window::is_annotation_only(" [unclosed note"));
    TEST_REQUIRE(!whisper_window::is_annotation_only(" you"));
    TEST_REQUIRE(!whisper_window::is_annotation_only(" [Music] During the war, the states formed a government."));
    TEST_REQUIRE(!whisper_window::is_annotation_only(" Thank you. (laughs)"));
}

}  // namespace

int main() {
    RunTest(test_compression_ratio_flags_a_loop, "compression ratio flags a loop, not a sentence");
    RunTest(test_compression_ratio_of_no_text_is_zero, "compression ratio of no text is 0; spaces are stripped");
    RunTest(test_sparse_segment_is_a_long_segment_with_little_text, "sparse segment: >= 8 s with < 4 bytes/s, closed");
    RunTest(test_sparse_segment_starts_at_the_timestamp_before_its_text, "sparse segment starts at the timestamp before its text");
    RunTest(test_fallback_follows_openai_whisper, "fallback follows openai-whisper's limits");
    RunTest(test_silence_needs_both_numbers, "silence needs a high no-speech prob and a low logprob");
    RunTest(test_a_segment_takes_its_window_numbers_and_tokens, "a segment takes its window's numbers and tokens");
    RunTest(test_quiet_audio_is_below_minus_72_dbfs, "quiet audio: every sample below 2^-12 (about -72 dBFS)");
    RunTest(test_rest_of_window_is_skipped_only_when_long_and_quiet, "the rest of a window is skipped only when >= 5 s and quiet");
    RunTest(test_annotation_only_text_counts_as_no_text, "bracketed notes only, or nothing, count as no text");
    if (FailureCount() > 0) return 1;
    std::cout << "PASS all whisper window tests\n";
    return 0;
}
