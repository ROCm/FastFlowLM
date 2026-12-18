/// \file manifest.hpp
/// \brief Metadata for a single Qwen4 UD-IQ2_M generation, never a source of trust.
#pragma once

#include "nlohmann/json.hpp"

#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace flm::qwen4::adaptive {

inline constexpr size_t kManifestLimit = 4096;
inline constexpr std::array kAssetNames{
    "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
    "Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf",
    "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"};

struct AssetPin {
    uint64_t bytes;
    std::string sha256;
};
using PackagePins = std::array<AssetPin, kAssetNames.size()>;

/// Compare with a separately qualified set, not values taken from this folder.
/// No paths, providers, loader options or URLs are selected by this document.
inline void validate_manifest(std::string_view raw, const PackagePins& trusted) {
    using Json = nlohmann::json;
    using Event = Json::parse_event_t;
    if (raw.empty() || raw.size() > kManifestLimit || raw.find('\0') != raw.npos)
        throw std::runtime_error("invalid adaptive_moe.json size or encoding");

    // A normal DOM parse silently replaces duplicate keys. Check the decoded
    // keys before insertion, including escaped spellings of the same name.
    std::array<std::set<std::string>, 3> keys;
    const auto unique = [&](int depth, Event event, const Json& value) {
        if (event == Event::array_start || (event == Event::object_start && depth >= 3))
            throw std::runtime_error("invalid adaptive_moe.json structure");
        if (event == Event::object_start) keys[depth].clear();
        if (event == Event::key && !keys[depth - 1].insert(value.get<std::string>()).second)
            throw std::runtime_error("duplicate adaptive_moe.json key");
        return true;
    };
    const auto doc = Json::parse(raw, unique, false);
    if (!doc.is_object() || doc.size() != 3 ||
        !doc.contains("format") || doc["format"] != "flm.qwen4.ud-iq2-m" ||
        !doc.contains("version") || !doc["version"].is_number_unsigned() || doc["version"] != 1 ||
        !doc.contains("files") || !doc["files"].is_object() || doc["files"].size() != trusted.size())
        throw std::runtime_error("invalid adaptive_moe.json format, version or inventory");
    const auto& files = doc["files"];
    for (size_t i = 0; i < trusted.size(); ++i) {
        const auto& [bytes, digest] = trusted[i];
        const auto file = files.find(kAssetNames[i]);
        if (!bytes || digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != digest.npos ||
            file == files.end() || !file->is_object() || file->size() != 2 ||
            !file->contains("bytes") || !file->at("bytes").is_number_unsigned() ||
            file->at("bytes").get<uint64_t>() != bytes ||
            !file->contains("sha256") || file->at("sha256") != digest)
            throw std::runtime_error(std::string("unrecognized adaptive_moe.json entry: ") + kAssetNames[i]);
    }
}

} // namespace flm::qwen4::adaptive
