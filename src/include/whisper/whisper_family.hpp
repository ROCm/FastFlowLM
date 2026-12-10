/// \file whisper_family.hpp
/// \brief which catalog families are Whisper speech-to-text models
#pragma once

#include <string_view>

namespace flm {

/// \brief whether a catalog family (or top-level catalog key) is a Whisper model
/// \note whisper-v3 = large-v3 turbo, whisper = the original sizes (medium)
inline bool is_whisper_family(std::string_view family) {
    return family == "whisper-v3" || family == "whisper";
}

}  // namespace flm
