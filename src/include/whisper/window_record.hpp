/// \file window_record.hpp
/// \brief What Whisper decoded in each 30 s window, and openai-whisper's rules for redoing a window
/// \author FastFlowLM Team
/// \note Header only, no NPU code, so CPU unit tests can include it
#pragma once
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>
#include "lodepng/lodepng.h"

namespace whisper_window {

/// \brief openai-whisper transcribe() defaults, plus the sparse-segment trigger
constexpr float kTemperatures[] = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f};
constexpr float kCompressionRatioLimit = 2.4f;
constexpr float kLogprobLimit = -1.0f;
constexpr float kNoSpeechLimit = 0.6f;
constexpr double kSparseMinSeconds = 8.0;
constexpr double kSparseBytesPerSecond = 4.0;

/// \brief One segment generate() emitted: clip times and its tokens (opening timestamp, text, closing timestamp)
struct Segment {
    double start = 0.0;
    double end = 0.0;
    std::vector<int> tokens;
};

/// \brief The decode generate() kept for one window
struct Record {
    double start = 0.0;
    double length = 0.0;
    float temperature = 0.0f;
    float avg_logprob = 0.0f;
    float compression_ratio = 0.0f;
    float no_speech_prob = 0.0f;
    int attempts = 0;
    int decoder_steps = 0;
    int first_attempt_steps = 0;
    bool skipped = false;
    std::vector<int> tokens;
    std::vector<Segment> segments;
};

inline std::string strip(const std::string& text) {
    const char* space = " \t\n\v\f\r";
    const size_t begin = text.find_first_not_of(space);
    if (begin == std::string::npos) {
        return "";
    }
    return text.substr(begin, text.find_last_not_of(space) - begin + 1);
}

/// \brief Text bytes over zlib bytes of the stripped text; 0 for no text
inline float compression_ratio(const std::string& text) {
    const std::string stripped = strip(text);
    if (stripped.empty()) {
        return 0.0f;
    }
    std::vector<unsigned char> packed;
    const std::vector<unsigned char> bytes(stripped.begin(), stripped.end());
    if (lodepng::compress(packed, bytes) != 0 || packed.empty()) {
        return 0.0f;
    }
    return float(double(bytes.size()) / double(packed.size()));
}

/// \brief A closed segment of at least 8 s with under 4 bytes of text per second
/// \param seconds per token: its time for a timestamp, negative for any other token
/// \param pieces per token: its text bytes (empty for a special token)
inline bool has_sparse_segment(const std::vector<double>& seconds, const std::vector<std::string>& pieces) {
    bool open = false;
    double start = 0.0;
    std::string text;
    for (size_t i = 0; i < seconds.size(); i++) {
        if (seconds[i] < 0.0) {
            text += pieces[i];
            continue;
        }
        const double span = seconds[i] - start;
        const size_t bytes = strip(text).size();
        if (open && bytes > 0 && span >= kSparseMinSeconds && bytes / span < kSparseBytesPerSecond) {
            return true;
        }
        open = true;
        start = seconds[i];
        text.clear();
    }
    return false;
}

/// \brief Retry at a higher temperature (openai: compression ratio or logprob), unless the window looks silent
inline bool needs_fallback(float compression_ratio, float avg_logprob, float no_speech_prob, bool sparse) {
    if (no_speech_prob > kNoSpeechLimit && avg_logprob < kLogprobLimit) {
        return false;
    }
    return compression_ratio > kCompressionRatioLimit || avg_logprob < kLogprobLimit || sparse;
}

/// \brief openai's no-speech skip: the window's text is dropped
inline bool is_silent(float avg_logprob, float no_speech_prob) {
    return no_speech_prob > kNoSpeechLimit && avg_logprob <= kLogprobLimit;
}

/// \brief Peak level under which audio counts as near-digital silence: 2^-12, about -72 dBFS
constexpr float kQuietPeak = 1.0f / 4096.0f;
/// \brief Shortest quiet rest of a window that is skipped (pauses and clip joins are shorter)
constexpr double kQuietRestMinSeconds = 5.0;

/// \brief No sample reaches kQuietPeak
inline bool is_quiet(const float* samples, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (std::fabs(samples[i]) >= kQuietPeak) {
            return false;
        }
    }
    return true;
}

/// \brief A full window goes on at its end, not at its resume point, when the rest after that point is at least
///        kQuietRestMinSeconds long and nothing in it is audible
/// \param rest the samples from the resume point to the window's end
inline bool skip_rest_of_window(const float* rest, size_t count, int sample_rate) {
    return count >= kQuietRestMinSeconds * sample_rate && is_quiet(rest, count);
}

/// \brief Nothing but bracketed notes such as "[audio from video]" or "(music)", an unclosed one included, or no text
inline bool is_annotation_only(const std::string& text) {
    std::string outside;
    char closing = 0;
    for (char c : text) {
        if (closing != 0) {
            if (c == closing) {
                closing = 0;
            }
            continue;
        }
        if (c == '[') {
            closing = ']';
        } else if (c == '(') {
            closing = ')';
        } else {
            outside += c;
        }
    }
    return strip(outside).empty();
}

/// \brief The window a segment starting at this time came from: the last decoded window starting at or before it
inline const Record* window_at(const std::vector<Record>& windows, double start) {
    const Record* found = nullptr;
    for (const Record& window : windows) {
        if (!window.skipped && window.start <= start + 0.005) {
            found = &window;
        }
    }
    return found;
}

/// \brief The tokens of the window's segment that starts at this time; empty when none does
inline std::vector<int> segment_tokens(const Record& window, double start) {
    for (const Segment& segment : window.segments) {
        if (std::fabs(segment.start - start) < 0.005) {
            return segment.tokens;
        }
    }
    return {};
}

}  // namespace whisper_window
