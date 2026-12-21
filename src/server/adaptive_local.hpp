/// \file adaptive_local.hpp
/// \brief Resolve one local Chat owner. No device preparation, downloader, peer or replacement.
#pragma once

#include "AutoModel/all_models.hpp"
#include "models/qwen4/adaptive/startup.hpp"
#include "models/qwen4/adaptive/text_chat.hpp"

namespace flm::qwen4::adaptive {

// Ingress has already resolved aliases. Recheck the exact pair on the
// exclusive worker as well as at startup; never use the current-slot shortcut.
inline ModelLoadPlan resolve_local_chat(model_list& models, const std::string& tag,
                                        const std::string& model, const std::string& requested) {
    if (!models.single_local() || model != tag || tag == "model-faker" || !models.is_model_supported(tag))
        throw std::runtime_error("expected one canonical local Qwen4 model");
    auto plan = resolve_model_load(tag, models, requested);
    if (plan.tag != tag || plan.family != "qwen4" || plan.selection.provider != backend::kAdaptiveMoeProviderId)
        throw std::runtime_error("incompatible local Qwen4 model");
    check_adaptive_pair(plan.selection.backend, plan.info, frontend::FrontendRegistry::instance(),
                        backend::BackendRegistry::instance());
    return plan;
}

struct LocalChat {
    frontend::FrontendPtr engine;
    backend::BackendSelection selection;
    int prefill_chunk;
};

/// Called only during construction, before the listener is bound.
inline LocalChat load_local_chat(model_list& models, const program_args_t& args, flm_rt::device* device) {
    check_adaptive_options(args, args.backend);
    if (device) throw std::runtime_error("unexpected NPU on local Qwen4 server");
    auto plan = resolve_local_chat(models, args.model_tag, args.model_tag, args.backend);
    const auto path = models.get_load_path(plan.tag);
    auto folder = std::filesystem::absolute(args.model_dir).lexically_normal();
    if (folder.filename().empty()) folder = folder.parent_path();
    if (folder != std::filesystem::path(path) || plan.info.at("max_prefill_len") != catalog::kLocalModelPrefillChunk)
        throw std::runtime_error("local Qwen4 catalog does not match the selected package");
    auto engine = frontend::FrontendRegistry::instance().create(plan.family, nullptr, backend::kAdaptiveMoeProviderId);
    auto* chat = dynamic_cast<TextChat*>(engine.get());
    if (!chat) throw std::runtime_error("missing local Qwen4 text frontend");
    engine->set_server_mode(true);
    engine->set_prefix_limits(args.prefix_cache_mb, args.prefix_slots, args.prefix_min_gain, args.prefix_min_boundary);
    engine->load_model(path, plan.info, args.ctx_length, false, plan.selection.backend);
    if (engine->backend_id() != plan.selection.backend || !engine->manages_prefix_cache() ||
        engine->single_turn || !chat->generation_available())
        throw std::runtime_error("local Qwen4 generation not ready");
    engine->save_request_settings();
    return {std::move(engine), std::move(plan.selection),
            args.prefill_chunk_len == -1 ? catalog::kLocalModelPrefillChunk : args.prefill_chunk_len};
}

} // namespace flm::qwen4::adaptive
