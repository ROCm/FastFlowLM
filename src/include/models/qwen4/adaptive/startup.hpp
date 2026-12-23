/// \file startup.hpp
/// \brief Dedicated local package selection before loading extensions or probing the NPU.
#pragma once

#include "AutoModel/local_model_adaptive.hpp"
#include "models/qwen4/adaptive/attention.hpp"
#include "program_args.hpp"

#include <string_view>

namespace flm::qwen4::adaptive {

#ifdef FLM_ENABLE_ADAPTIVE_MOE
void install_package_reader();
void register_windows_provider();
#endif
#ifdef FLM_ADAPTIVE_STRIX_EXPERIMENT
// Only main.cpp, rest_handler.cpp and strix_experiment.cpp see this macro.
// Declare free functions here, never a member or an inline definition.
class TextChat;
namespace strix {
void register_provider(); // the Windows provider unless a supervisor launched us
// After adaptive_startup(). Null when unsupervised; otherwise requires
// loopback and returns the wait that replaces the console's.
auto supervised_wait(std::string_view host) -> void (*)();
void log_input(const TextChat& chat, const std::string& request_id);
int finish(int code); // after the server and its generation have unwound
}
#endif

/// The CLI checks the positional argument before replacing it with a local tag.
/// Check all other options again at the actual server boundary.
inline void check_adaptive_options(const program_args_t& args, std::string_view requested) {
    if (args.command != "serve" || args.family != "qwen4" || args.model_dir.empty() ||
        (!requested.empty() && requested != backend::kAdaptiveMoeBackendId))
        throw std::runtime_error("adaptive_moe.json requires serve --model-dir <folder> --family qwen4 "
                                 "with the adaptive-moe backend");
    if (args.max_loaded_models != 1 || !args.second_model_tag.empty() || args.auto_model ||
        !args.auto_models.empty() || args.asr || args.embed || !args.tts_tag.empty() || !args.decision.empty() ||
        !args.model_extensions.empty())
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
}

/// Only inspect marker names here. A positive result is an option check,
/// not authorization to read weights, open the runtime or launch a server.
inline bool adaptive_startup(const program_args_t& args, std::string_view configured,
                             void (*on_marker)() = nullptr) {
    const auto requested = args.backend.empty() ? configured : std::string_view(args.backend);
    if (args.model_dir.empty() || !catalog::check_adaptive_package(args.model_dir, on_marker)) {
        if (requested == backend::kAdaptiveMoeBackendId &&
            (args.command == "serve" || args.command == "run" || args.command == "bench"))
            throw std::runtime_error("adaptive-moe requires --model-dir with adaptive_moe.json");
        return false;
    }
    if (!args.model_tag.empty() && args.model_tag != "model-faker")
        throw std::runtime_error("adaptive_moe.json requires serve --model-dir <folder> --family qwen4 "
                                 "without a positional model");
    check_adaptive_options(args, requested);
    return true;
}

inline void check_adaptive_traits(const backend::BackendTraits& traits) {
    if (traits.needs_npu_device || traits.needs_npu_xclbin || traits.supports_preemption ||
        traits.max_context_length != attention_capacity || traits.features.bits)
        throw std::invalid_argument("incompatible adaptive Qwen4 provider");
}

/// No family-only fallback: a Qwen4 NPU frontend can coexist with the text
/// frontend. Validate the pair without constructing either engine.
inline void check_adaptive_pair(const std::string& id, const nlohmann::json& info,
                                const auto& frontends, const auto& backends) {
    constexpr auto provider = backend::kAdaptiveMoeProviderId;
    if (id != backend::kAdaptiveMoeBackendId ||
        info.value(backend::kBackendKey, "") != id ||
        info.value(backend::kBackendProviderKey, "") != provider ||
        info.value("frontend_provider", "") != provider ||
        frontends.generation_provider("qwen4", provider) != provider ||
        !backends.has_provider("qwen4", id, provider))
        throw std::runtime_error("missing dedicated adaptive-moe provider pair");
    check_adaptive_traits(backends.traits("qwen4", id, provider));
}

inline void check_adaptive_pair(const catalog::LocalModelEntry& local, const auto& frontends, const auto& backends) {
    check_adaptive_pair(local.backend, local.entry, frontends, backends);
}

} // namespace flm::qwen4::adaptive
