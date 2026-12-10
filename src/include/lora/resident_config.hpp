// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file resident_config.hpp
/// \brief Startup-only resident LoRA configuration shared by CLI and server.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

inline constexpr std::size_t kMaxResidentLoraAdapters = 16;
inline constexpr std::size_t kDefaultMaxResidentLoraMb = 2048;

struct resident_lora_config {
    std::vector<std::pair<std::string, std::string>> adapters;
    std::string default_id;
    std::size_t max_resident_mb = kDefaultMaxResidentLoraMb;
};

inline resident_lora_config read_resident_lora_config(const std::string& filename) {
    namespace fs = std::filesystem;
    std::ifstream input(filename);
    if (!input) {
        throw std::invalid_argument("Cannot open resident LoRA config: " + filename);
    }
    nlohmann::json j;
    try {
        input >> j;
    } catch (const std::exception& e) {
        throw std::invalid_argument("Invalid JSON in resident LoRA config: " + std::string(e.what()));
    }
    if (!j.is_object() || !j.contains("adapters") || !j["adapters"].is_array() ||
        j["adapters"].empty() || j["adapters"].size() > kMaxResidentLoraAdapters) {
        throw std::invalid_argument(
            "Resident LoRA config requires 1 to " + std::to_string(kMaxResidentLoraAdapters) + " adapters");
    }

    resident_lora_config result;
    if (j.contains("max_resident_mb")) {
        const auto& mb = j["max_resident_mb"];
        if (!mb.is_number_integer() || mb.get<std::int64_t>() <= 0) {
            throw std::invalid_argument("Resident LoRA max_resident_mb must be a positive integer");
        }
        result.max_resident_mb = static_cast<std::size_t>(mb.get<std::int64_t>());
    }

    const fs::path config_dir = fs::absolute(filename).parent_path();
    std::unordered_set<std::string> ids;
    for (const auto& entry : j["adapters"]) {
        if (!entry.is_object() || !entry.contains("id") || !entry["id"].is_string() ||
            !entry.contains("path") || !entry["path"].is_string()) {
            throw std::invalid_argument("Each resident LoRA entry must be an object with string 'id' and 'path'");
        }
        const std::string id = entry["id"].get<std::string>();
        if (id.empty() || !ids.insert(id).second) {
            throw std::invalid_argument("Resident LoRA IDs must be nonempty and unique");
        }
        fs::path path(entry["path"].get<std::string>());
        if (path.empty()) {
            throw std::invalid_argument("Resident LoRA path must not be empty");
        }
        if (path.is_relative()) {
            path = config_dir / path;
        }
        std::error_code ec;
        if (!fs::is_directory(path, ec) || ec) {
            throw std::invalid_argument("Resident LoRA directory missing: " + path.string());
        }
        result.adapters.emplace_back(id, path.lexically_normal().string());
    }

    if (!j.contains("default")) {
        result.default_id = result.adapters.front().first;
    } else if (!j["default"].is_null()) {
        if (!j["default"].is_string() || j["default"].get<std::string>().empty()) {
            throw std::invalid_argument("Resident LoRA default must be a registered ID string or null");
        }
        result.default_id = j["default"].get<std::string>();
    }
    if (!result.default_id.empty() && !ids.contains(result.default_id)) {
        throw std::invalid_argument("Resident LoRA default ID is not registered: " + result.default_id);
    }
    return result;
}
