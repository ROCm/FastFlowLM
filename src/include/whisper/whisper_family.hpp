/// \file whisper_family.hpp
/// \brief which catalog families are speech-to-text models
#pragma once

#include <string_view>

namespace flm {

/// \brief whether a catalog family (or top-level catalog key) is a Whisper model
/// \note whisper-v3 = large-v3 turbo, whisper = the original sizes (medium)
inline bool is_whisper_family(std::string_view family) {
    return family == "whisper-v3" || family == "whisper";
}

/// \brief whether the catalog lists a family as speech-to-text only: Whisper, r2t2 (Qwen3-ASR)
///        and cohere-transcribe2
inline bool is_transcription_only_family(std::string_view family) {
    return is_whisper_family(family) || family == "r2t2" || family == "cohere-transcribe2";
}

}  // namespace flm
