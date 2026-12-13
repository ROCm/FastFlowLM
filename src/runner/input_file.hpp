/// \file input_file.hpp
/// \brief How `/input <file>` in flm run treats a file: audio by its extension, text only when it is UTF-8
/// \author FastFlowLM Team
/// \note Header only, so CPU unit tests can include it
#pragma once
#include <algorithm>
#include <cctype>
#include <iterator>
#include <string>

namespace cli_input {

/// \brief Audio extensions: every format the audio decoder reads, and AAC, which it refuses with its reason
constexpr const char* kAudioExtensions[] = {"wav", "wave", "aif", "aiff", "w64", "rf64", "flac", "mp3", "ogg",
                                            "oga",  "opus", "webm", "mka", "m4a", "aac"};

/// \brief The file's extension in lower case, without the dot; empty when it has none
inline std::string extension(const std::string& filename) {
    const size_t dot = filename.find_last_of('.');
    const size_t slash = filename.find_last_of("/\\");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return "";
    }
    std::string ext = filename.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return ext;
}

inline bool is_audio_file(const std::string& filename) {
    const std::string ext = extension(filename);
    return std::any_of(std::begin(kAudioExtensions), std::end(kAudioExtensions),
                       [&ext](const char* audio) { return ext == audio; });
}

/// \brief Strict UTF-8, as the tokenizer requires: no stray or missing continuation bytes, no overlong forms,
///        no surrogates, nothing above U+10FFFF
inline bool is_utf8(const std::string& text) {
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char lead = (unsigned char)text[i];
        if (lead < 0x80) {
            i++;
            continue;
        }
        int continuation = 0;
        unsigned int code = 0;
        if (lead >= 0xC2 && lead <= 0xDF) {
            continuation = 1;
            code = lead & 0x1F;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            continuation = 2;
            code = lead & 0x0F;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            continuation = 3;
            code = lead & 0x07;
        } else {
            return false;
        }
        if (i + continuation >= text.size()) {
            return false;
        }
        for (int k = 1; k <= continuation; k++) {
            const unsigned char next = (unsigned char)text[i + k];
            if ((next & 0xC0) != 0x80) {
                return false;
            }
            code = (code << 6) | (next & 0x3F);
        }
        const bool overlong = (continuation == 2 && code < 0x800) || (continuation == 3 && code < 0x10000);
        const bool surrogate = code >= 0xD800 && code <= 0xDFFF;
        if (overlong || surrogate || code > 0x10FFFF) {
            return false;
        }
        i += continuation + 1;
    }
    return true;
}

}  // namespace cli_input
