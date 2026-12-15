// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_media.hpp
/// \brief What the d1 decision models (D1DecisionModel: d1-omni:2b, D1oDecisionModel: d1-omni:600m) share: a
///        request's media items read into bytes or samples (with this server's limits and refusals), and the reply's
///        JSON.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "decision/d1_contract.hpp"

namespace flm::d1_media {

/// A file's bytes (std::runtime_error when it cannot be opened).
std::string read_file(const std::filesystem::path& p);

/// The reply body: json.dumps of the package's answer dict (ints stay ints, key order kept).
nlohmann::ordered_json to_json(const flm::d3::PyValue& v);

/// The bytes of a media item given as a file path, base64 data or a data: URL of `kind` (image | audio), at most
/// `max_bytes`; `noun` names it in refusals ("picture", "audio clip"). The item's value must be a string.
std::string item_bytes(const flm::d1::Media& m, const std::string& kind, const std::string& noun, long long max_bytes);

/// A mono clip at its own sampling rate.
struct Wave {
    std::vector<float> samples;
    int rate = 0;
};

/// An audio item: a file path, base64 data / a data: URL (decoded, at most `max_bytes`), or a waveform with its
/// sampling_rate (1-D, or 2-D in either channel layout); channels averaged. Refused when empty or not finite.
Wave audio_wave(const flm::d1::Media& m, long long max_bytes);

}  // namespace flm::d1_media
