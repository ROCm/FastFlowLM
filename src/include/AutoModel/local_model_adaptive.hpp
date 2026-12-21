/// \file local_model_adaptive.hpp
/// \brief Reserve the adaptive MoE manifest even when no reader is available.
#pragma once
#include "AutoModel/local_model_entry.hpp"

namespace flm::catalog {

inline constexpr const char* kAdaptiveMoeMarker = "adaptive_moe.json";
inline const bool kAdaptiveMoePackageRegistered = register_local_package_format(
    {"Adaptive MoE package", kAdaptiveMoeMarker, backend::kAdaptiveMoeBackendId,
     "-adaptive-moe", nullptr, true, "qwen4"});

/// Refuse a reserved package before loading extensions or probing the NPU.
/// Leave ordinary folders alone; registration rechecks the markers before reading.
inline bool check_adaptive_package(const std::filesystem::path& folder, void (*on_marker)()) {
    namespace fs = std::filesystem;
    const auto absolute = fs::absolute(folder).lexically_normal();
    std::error_code error;
    const auto status = fs::symlink_status(absolute / kAdaptiveMoeMarker, error);
    if (status.type() == fs::file_type::not_found) return false;
    if (error) throw std::runtime_error("cannot inspect adaptive_moe.json: " + error.message());
    if (on_marker) on_marker();
    if (local_detail::resolve_format(absolute).marker != kAdaptiveMoeMarker)
        throw std::runtime_error("adaptive_moe.json changed during package selection");
    return true;
}

}  // namespace flm::catalog
