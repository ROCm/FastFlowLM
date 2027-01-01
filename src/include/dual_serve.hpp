/// \file dual_serve.hpp
/// \brief `flm serve <model> <second_model>`: two chat models that stay loaded together, one on the NPU and one on the GPU
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "AutoModel/model_backend.hpp"
#include "AutoModel/model_catalog_overlay.hpp"
#include "model_list.hpp"
#include "model_residency.hpp"
#include "program_args.hpp"

namespace flm::residency {

/// \brief what the command line sets for every model; calibrated_peak_mib() adds what depends on the model
inline SettingsEligibility requested_settings(const program_args_t& args) {
    SettingsEligibility s;
    s.max_loaded_models = args.max_loaded_models;
    s.prefix_slots = args.prefix_slots;
    s.prefix_cache_mb = args.prefix_cache_mb;
    s.prefix_min_gain = args.prefix_min_gain;
    s.prefix_min_boundary = args.prefix_min_boundary;
    s.prefill_chunk_len_arg = args.prefill_chunk_len;
    return s;
}

/// \brief the host memory a model was measured to need while it loads on this backend with these settings
/// \param settings requested_settings() of the command line
/// \param device_class resolved device class ("npu", "gpu", "cpu", or empty)
/// \param effective_ctx resolved context length for the model
/// \return MiB; 0 when it was not measured, so the model can only be loaded alone
inline std::uint64_t calibrated_peak_mib(const nlohmann::json& info, const flm::backend::BackendSelection& selection,
                                         std::string_view frontend_provider, SettingsEligibility settings,
                                         std::string_view device_class, long long effective_ctx) {
    settings.builtin_frontend = frontend_provider == flm::backend::kBuiltinProviderId;
    settings.builtin_backend = selection.provider == flm::backend::kBuiltinProviderId;
    settings.has_device = !device_class.empty();
    settings.effective_ctx = effective_ctx;
    settings.default_ctx = info.value("default_context_length", 0LL);
    settings.prefix_slots = flm::catalog::model_prefix_slots(info, settings.prefix_slots); // non-default, like the flag
    if (!settings_calibrated(settings)) return 0;
    const auto estimates = info.find("residency_peak_mib");
    if (estimates == info.end() || !estimates->is_object()) return 0;
    const auto it = estimates->find(selection.backend);
    return it != estimates->end() && it->is_number_unsigned() ? it->get<std::uint64_t>() : 0;
}

/// \brief the host memory a model was measured to need while it loads on this backend with these settings
/// \param settings requested_settings() of the command line
/// \param ctx_length the --ctx-len the server applies, -1 for each model's default
/// \return MiB; 0 when it was not measured, so the model can only be loaded alone
inline std::uint64_t calibrated_peak_mib(const nlohmann::json& info, const flm::backend::BackendSelection& selection,
                                         std::string_view frontend_provider, SettingsEligibility settings, int ctx_length) {
    return calibrated_peak_mib(info, selection, frontend_provider, settings,
                               flm::backend::device_for_backend(selection.backend),
                               flm::context_length_for(info, ctx_length));
}

/// \brief check that args.model_tag and args.second_model_tag can stay loaded together, before anything is
///        downloaded or loaded
/// \param frontend_provider the provider of the frontend a catalog entry would run on
/// \return both canonical tags, in the order given
/// \throws std::exception naming the model and the reason
inline std::pair<std::string, std::string> validate_dual_serve_models(
    const model_list& models, const program_args_t& args,
    const std::function<std::string(const nlohmann::json&)>& frontend_provider) {
    struct Model {
        std::string tag;
        nlohmann::json info;
        flm::backend::BackendSelection selection;
        std::string device;
    };
    const auto look_up = [&](const std::string& given) {
        Model m;
        m.tag = models.rectify_model_tag(given);
        if (!models.all_tags.count(m.tag))
            throw std::invalid_argument("unknown model '" + given + "'; `flm list` shows the tags");
        m.info = models.get_model_info(m.tag).second;
        if (!model_list::capabilities_of(m.info).completion)
            throw std::invalid_argument(m.tag + " is not a chat model");
        m.selection = flm::backend::resolve_model_backend(m.info, args.backend);
        m.device = flm::backend::device_for_backend(m.selection.backend);
        return m;
    };
    const Model first = look_up(args.model_tag), second = look_up(args.second_model_tag);
    if (first.tag == second.tag) throw std::invalid_argument(first.tag + " is named twice");
    if (first.device == second.device || first.device.empty() || second.device.empty())
        throw std::invalid_argument(first.tag + " runs on the " + first.device + " and " + second.tag + " on the " + second.device +
                                    "; name one NPU and one GPU model (--backend and FLM_BACKEND apply to both)");

    const auto settings = requested_settings(args);
    const int ctx_length = args.ctx_length == -1 ? -1 : std::max(args.ctx_length, 512); // as the server applies it
    for (const auto* m : {&first, &second}) {
        if (calibrated_peak_mib(m->info, m->selection, frontend_provider(m->info), settings, ctx_length)) continue;
        std::string reason = "its memory use next to another model has not been measured on this backend";
        for (const auto& [flag, value] : {std::pair{"--prefix-slots", args.prefix_slots}, {"--prefix-cache-mb", args.prefix_cache_mb},
                                          {"--prefix-min-gain", args.prefix_min_gain}, {"--prefix-min-boundary", args.prefix_min_boundary},
                                          {"--prefill-chunk-len", args.prefill_chunk_len}})
            if (value != -1) reason = std::string(flag) + " changes its memory use; two models start only with the default";
        const auto default_ctx = m->info.value("default_context_length", 0LL);
        if (ctx_length > default_ctx)
            reason = "--ctx-len " + std::to_string(ctx_length) + " is above its default of " + std::to_string(default_ctx) +
                     ", the most two models start with";
        throw std::invalid_argument(m->tag + ": " + reason);
    }
    if (!peers_compatible(first.info.value("residency_group", std::string()), second.info.value("residency_group", std::string())))
        throw std::invalid_argument(first.tag + " and " + second.tag + " have not been measured together");
    return {first.tag, second.tag};
}

}  // namespace flm::residency
