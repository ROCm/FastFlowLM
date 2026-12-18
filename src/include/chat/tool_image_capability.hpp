#pragma once

#include "AutoModel/backend_contract.hpp"
#include "chat/tool_images.hpp"

#include <string_view>

namespace flm::chat {

inline ToolImageLayout model_tool_image_layout(const nlohmann::json& info,
                                               std::string_view selected_backend,
                                               std::string_view selected_provider) {
    const bool native = selected_backend == backend::kFlmBackendId &&
                        selected_provider == backend::kBuiltinProviderId;
    const auto frontend_provider = info.value("frontend_provider", std::string());
    const bool qwen_oga = selected_backend == backend::kOgaHipepBackendId &&
                          selected_provider == backend::kBuiltinProviderId &&
                          (frontend_provider.empty() || frontend_provider == backend::kBuiltinProviderId) &&
                          info.value("details", nlohmann::json::object()).value("family", std::string()) == "qwen3.5";
    if (!native && !qwen_oga) return ToolImageLayout::none;
    const auto layout = info.value("tool_image_layout", std::string());
    if (layout == "ordered") return ToolImageLayout::ordered;
    if (layout == "text_first") return ToolImageLayout::text_first;
    return ToolImageLayout::none;
}

}  // namespace flm::chat
