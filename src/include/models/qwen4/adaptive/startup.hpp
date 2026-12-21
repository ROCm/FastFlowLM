/// \file startup.hpp
/// \brief Dedicated local package selection before loading extensions or probing the NPU.
#pragma once

#include "AutoModel/local_model_adaptive.hpp"
#include "models/qwen4/adaptive/attention.hpp"
#include "program_args.hpp"

#include <string_view>

namespace flm::qwen4::adaptive {

/// Only inspect marker names here. A positive result is an option check,
/// not authorization to read weights, open the runtime or launch a server.
inline bool adaptive_startup(const program_args_t& args, std::string_view configured) {
    const auto requested = args.backend.empty() ? configured : std::string_view(args.backend);
    if (args.model_dir.empty() || !catalog::check_adaptive_package(args.model_dir)) {
        if (requested == backend::kAdaptiveMoeBackendId &&
            (args.command == "serve" || args.command == "run" || args.command == "bench"))
            throw std::runtime_error("adaptive-moe requires --model-dir with adaptive_moe.json");
        return false;
    }
    if (args.command != "serve" || args.family != "qwen4" ||
        (!args.model_tag.empty() && args.model_tag != "model-faker") ||
        (!requested.empty() && requested != backend::kAdaptiveMoeBackendId))
        throw std::runtime_error("adaptive_moe.json requires serve --model-dir <folder> --family qwen4 "
                                 "with the adaptive-moe backend");
    if (args.max_loaded_models != 1 || args.auto_model || !args.auto_models.empty() ||
        args.asr || args.embed || !args.decision.empty() || !args.model_extensions.empty())
        throw std::runtime_error("adaptive-moe requires a single model without Auto, auxiliaries or extensions");
    if (args.dry_run || args.force_redownload || args.update || args.check_updates)
        throw std::runtime_error("adaptive-moe uses a read-only local package, not a pull or update");
    if (args.think_override.value_or(false) || args.tools_override.value_or(false) || !args.raw_path_dir.empty())
        throw std::runtime_error("adaptive-moe supports text chat without thinking, tools or media");
    const auto off = [](int n) { return n == -1 || n == 0; };
    if (args.preemption || args.kv_cache_bits || !args.xclbin_folder.empty() ||
        !args.kv_spill_dir.empty() || !off(args.prefix_slots) || !off(args.prefix_cache_mb) ||
        args.prefix_min_gain != -1 || args.prefix_min_boundary != -1)
        throw std::runtime_error("adaptive-moe cannot use NPU options, prefix snapshots or KV spill");
    if (args.ctx_length != -1 && args.ctx_length != attention_capacity)
        throw std::runtime_error("adaptive-moe context length is fixed at 2048");
    if (args.prefill_chunk_len != -1 && (args.prefill_chunk_len < 512 ||
                                         args.prefill_chunk_len > catalog::kLocalModelPrefillChunk))
        throw std::runtime_error("adaptive-moe requires a prefill chunk length in 512..4096");
    return true;
}

inline void check_adaptive_traits(const backend::BackendTraits& traits) {
    if (traits.needs_npu_device || traits.needs_npu_xclbin || traits.supports_preemption ||
        traits.max_context_length != attention_capacity || traits.features.bits)
        throw std::invalid_argument("incompatible adaptive Qwen4 provider");
}

/// No family-only fallback: a Qwen4 NPU frontend can coexist with the text
/// frontend. Validate the pair without constructing either engine.
inline void check_adaptive_pair(const catalog::LocalModelEntry& local, const auto& frontends, const auto& backends) {
    constexpr auto provider = backend::kAdaptiveMoeProviderId;
    if (local.backend != backend::kAdaptiveMoeBackendId ||
        local.entry.value(backend::kBackendKey, "") != local.backend ||
        local.entry.value(backend::kBackendProviderKey, "") != provider ||
        local.entry.value("frontend_provider", "") != provider ||
        frontends.generation_provider("qwen4", provider) != provider ||
        !backends.has_provider("qwen4", local.backend, provider))
        throw std::runtime_error("missing dedicated adaptive-moe provider pair");
    check_adaptive_traits(backends.traits("qwen4", local.backend, provider));
}

} // namespace flm::qwen4::adaptive
