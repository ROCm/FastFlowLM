/// \file catalog.hpp
/// \brief Metadata-only reader for an independently pinned package. Not a provider registration.
#pragma once

#include "models/qwen4/adaptive/attention.hpp"
#include "models/qwen4/adaptive/package_files.hpp"

namespace flm::qwen4::adaptive {

struct CatalogReader {
    PackagePins trusted;

    static std::set<std::string> names() {
        std::set<std::string> files{kAssetNames.begin(), kAssetNames.end()};
        files.insert(catalog::kAdaptiveMoeMarker);
        return files;
    }

    // Check again at both handoffs. A catalog overlay, a dependant, or an
    // entry for another provider must not select this generation.
    template<class Json>
    static void check_entry(const std::string& path, const Json& info) {
        constexpr auto error = "expected a dedicated adaptive Qwen4 text entry";
        const auto matches = [](const Json& obj, const char* key, const auto& value) {
            const auto it = obj.find(key);
            return it != obj.end() && *it == value;
        };
        if (path.empty() || !matches(info, "name", path) || !matches(info, "local", true) ||
            !matches(info, "url", "local") || !matches(info, "files", Json(names())) ||
            !matches(info, "backend", backend::kAdaptiveMoeBackendId) ||
            !matches(info, "backend_provider", backend::kAdaptiveMoeProviderId) ||
            !matches(info, "frontend_provider", backend::kAdaptiveMoeProviderId) ||
            !matches(info, "default_context_length", attention_capacity) ||
            !info.at("default_context_length").is_number_integer() ||
            !matches(info, "vlm", false) || !matches(info, "tools", false) || !info.contains("details"))
            throw std::invalid_argument(error);
        const auto& details = info.at("details");
        if (!matches(details, "family", "qwen4") || !matches(details, "think", false) ||
            details.contains("think_toggleable"))
            throw std::invalid_argument(error);
        for (const auto* key : {"asr", "model_kind", "label", "base_model", "base_model_path",
                                "draft_model_path", "xclbin_folder", "file_sources", "preferred_source"})
            if (info.contains(key)) throw std::invalid_argument(error);
    }

    catalog::LocalPackageFacts operator()(const std::filesystem::path& folder, const std::string&) const {
        PackageFiles::inspect(folder, trusted);
        catalog::LocalPackageFacts facts;
        facts.files = names();
        facts.package_limit = attention_capacity;
        facts.entry_extra = {{backend::kBackendProviderKey, backend::kAdaptiveMoeProviderId},
                             {"frontend_provider", backend::kAdaptiveMoeProviderId}};
        return facts;
    }
};

} // namespace flm::qwen4::adaptive
