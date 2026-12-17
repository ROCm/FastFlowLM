#include "chat/tool_image_capability.hpp"

#include <cstdio>

int main() {
    using flm::chat::ToolImageLayout;
    using flm::chat::model_tool_image_layout;
    nlohmann::json model = {
        {"details", {{"family", "qwen3.5"}}},
        {"tool_image_layout", "text_first"}
    };
    std::string selected_backend = flm::backend::kOgaHipepBackendId;
    std::string selected_provider = flm::backend::kBuiltinProviderId;
    const auto expect = [&](ToolImageLayout layout, const char* case_name) {
        if (model_tool_image_layout(model, selected_backend, selected_provider) == layout) return true;
        std::fprintf(stderr, "FAIL %s\n", case_name);
        return false;
    };
    bool ok = expect(ToolImageLayout::text_first, "implicit built-in frontend");
    model["frontend_provider"] = flm::backend::kBuiltinProviderId;
    ok = expect(ToolImageLayout::text_first, "explicit built-in frontend") && ok;
    model["frontend_provider"] = "extension";
    ok = expect(ToolImageLayout::none, "extension frontend") && ok;
    model.erase("frontend_provider");
    selected_provider = "extension";
    ok = expect(ToolImageLayout::none, "extension backend") && ok;
    selected_provider = flm::backend::kBuiltinProviderId;
    model["details"]["family"] = "other-vlm";
    ok = expect(ToolImageLayout::none, "unverified family") && ok;
    model["details"]["family"] = "qwen3.5";
    selected_backend = flm::backend::kFlmBackendId;
    ok = expect(ToolImageLayout::text_first, "native path unchanged") && ok;
    return ok ? 0 : 1;
}
