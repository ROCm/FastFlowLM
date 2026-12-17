/// \file whisper_family.hpp
/// \brief which catalog families are speech models (speech to text, and text to speech)
#pragma once

#include <string_view>

namespace flm {

/// \brief whether a catalog family (or top-level catalog key) is a Whisper model
/// \note whisper-v3 = large-v3 turbo, whisper = the original sizes (medium)
inline bool is_whisper_family(std::string_view family) {
    return family == "whisper-v3" || family == "whisper";
}

/// \brief whether a family is served by a speech-to-text engine of its own beside the chat model
///        (`flm serve -a`, never the main model): cohere-transcribe2, parakeet-tdt-v2 and parakeet-tdt-v3
inline bool is_engine_asr_family(std::string_view family) {
    return family == "cohere-transcribe2" || family == "parakeet-tdt-v2" || family == "parakeet-tdt-v3";
}

/// \brief whether a family runs on the Qwen3-ASR engine and frontend (Qwen3_ASR): r2t2 (Confucius4-R2T2) and qwen3-asr
inline bool is_qwen3_asr_family(std::string_view family) {
    return family == "r2t2" || family == "qwen3-asr";
}

/// \brief whether the catalog lists a family as speech-to-text only: Whisper, r2t2 and qwen3-asr (Qwen3-ASR),
///        cohere-transcribe2, parakeet-tdt-v2 and parakeet-tdt-v3
inline bool is_transcription_only_family(std::string_view family) {
    return is_whisper_family(family) || is_qwen3_asr_family(family) || is_engine_asr_family(family);
}

/// \brief whether a family is a text-to-speech model (`flm tts`, `flm serve <tag>` or `--tts <tag>`, POST
///        /v1/audio/speech): qwen3-tts
inline bool is_tts_family(std::string_view family) {
    return family == "qwen3-tts";
}

}  // namespace flm
