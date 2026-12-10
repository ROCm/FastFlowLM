/// \file tool_images.hpp
/// \brief Tool-result layout required by a request or supported by a model package.
#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <cstdint>
#include <vector>

namespace flm::chat {
enum class ToolImageLayout { none, text_first, ordered };

struct ToolImageRequest {
    std::string image, trailing_text;
    ToolImageLayout layout() const {
        return !trailing_text.empty() ? ToolImageLayout::ordered :
               !image.empty() ? ToolImageLayout::text_first : ToolImageLayout::none;
    }
};

inline bool tool_image_result(const nlohmann::ordered_json& msg) {
    if (!msg.is_object() || !msg.contains("role") || msg["role"] != "tool") return false;
    const auto parts = msg.find("content");
    if (parts == msg.end() || !parts->is_array()) return false;
    for (const auto& part : *parts)
        if (part.contains("type") && part["type"] == "image_url") return true;
    return false;
}

// The legacy checksum is additive: exchanging equal-sized pieces can leave it unchanged.
// Include the call ID, the ordered text/placeholder sequence, and the image data in that order.
inline std::uint64_t tool_image_checksum(const nlohmann::ordered_json& message) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char* key : {"role", "tool_call_id", "content", "images"}) {
        const auto field = message.find(key);
        if (field != message.end())
            for (unsigned char byte : field->dump()) hash = (hash ^ byte) * 1099511628211ULL;
    }
    return hash;
}

// Templates can render distinct IDs or adjacent content blocks to identical tokens.
// Bind each successfully prepared tool image to its normalized result in the engine cache;
// ordinary user images keep their original pixel/grid hash, including in mixed histories.
class ToolImageCacheKeys {
    std::vector<std::uint64_t> keys_;
public:
    void record(const nlohmann::ordered_json& result, std::size_t begin, std::size_t end) {
        if (begin == end) return;
        keys_.resize(begin, 0);
        const auto key = tool_image_checksum(result);
        keys_.resize(end, key ? key : 1);
    }
    std::uint64_t bind(std::size_t i, std::uint64_t pixels) const {
        if (i >= keys_.size() || !keys_[i]) return pixels;
        auto key = keys_[i];
        for (unsigned n = 0; n < 8; ++n, key >>= 8) pixels = (pixels ^ (key & 0xff)) * 1099511628211ULL;
        return pixels ? pixels : 1;
    }
};

inline ToolImageRequest tool_image_request(const nlohmann::ordered_json& messages, bool adapter_paths = false) {
    ToolImageRequest result;
    for (size_t m = 0; m < messages.size(); ++m) {
        const auto& msg = messages[m];
        if (!tool_image_result(msg)) continue;
        bool image_seen = false;
        const auto& parts = msg["content"];
        for (size_t c = 0; c < parts.size(); ++c) {
            const auto& part = parts[c];
            if (!part.contains("type")) continue;
            auto path = [&](const char* suffix) -> std::string {
                if (adapter_paths && part.contains("_source_path")) return part.at("_source_path").get<std::string>();
                return "messages[" + std::to_string(m) + "].content[" + std::to_string(c) + "]" + suffix;
            };
            if (part["type"] == "image_url") {
                image_seen = true;
                if (result.image.empty()) result.image = path(".image_url");
            } else if (image_seen && part["type"] == "text" && part.contains("text") &&
                       part["text"].is_string() && part["text"] != "" && result.trailing_text.empty()) {
                result.trailing_text = path(".text");
            }
        }
    }
    return result;
}
} // namespace flm::chat
