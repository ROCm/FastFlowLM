/// \file context_length.hpp
/// \brief The context length a model is loaded with, decided in one place
/// \note Read by the loader (resolve_context_length in automodel.cpp) and by
///       the capability record that GET /v1/models reports
///       (model_list::capabilities_of), so the listing cannot name a context
///       the loader would not use.
#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

namespace flm {

/// \brief Read the model's native maximum context length from its directory on disk.
/// Checks genai_config.json (model.context_length) and config.json
/// (max_position_embeddings, falling back to text_config.max_position_embeddings).
/// Returns 0 when neither file states a positive integer ceiling.
inline std::uint32_t read_model_max_context_length(const std::filesystem::path& model_dir) {
    if (model_dir.empty()) return 0;
    auto read_positive_u32 = [](const nlohmann::json& obj, const char* key) -> std::uint32_t {
        if (!obj.is_object()) return 0;
        const auto it = obj.find(key);
        if (it == obj.end() || !it->is_number_integer()) return 0;
        const auto val = it->get<long long>();
        return (val > 0 && val <= 0xFFFFFFFFLL) ? static_cast<std::uint32_t>(val) : 0;
    };
    auto parse_file = [](const std::filesystem::path& p, nlohmann::json& out) -> bool {
        std::ifstream f(p, std::ios::binary);
        if (!f.is_open()) return false;
        try {
            out = nlohmann::json::parse(f);
            return out.is_object();
        } catch (const std::exception&) {
            return false;
        }
    };
    std::uint32_t limit = 0;
    auto tighten = [&](std::uint32_t v) {
        if (v == 0) return;
        if (limit == 0 || v < limit) limit = v;
    };
    nlohmann::json genai;
    if (parse_file(model_dir / "genai_config.json", genai)) {
        const auto m = genai.find("model");
        if (m != genai.end() && m->is_object()) {
            tighten(read_positive_u32(*m, "context_length"));
        }
    }
    nlohmann::json cfg;
    if (parse_file(model_dir / "config.json", cfg)) {
        std::uint32_t mpe = read_positive_u32(cfg, "max_position_embeddings");
        if (mpe == 0) {
            const auto tc = cfg.find("text_config");
            if (tc != cfg.end() && tc->is_object()) {
                mpe = read_positive_u32(*tc, "max_position_embeddings");
            }
        }
        tighten(mpe);
    }
    return limit;
}

/// \brief whether an entry is a single-turn model (a dedicated translation
///        model, say), which keeps its own context whatever --ctx-len says
template <typename Json>
bool is_single_turn(const Json& model_info) {
    const auto label = model_info.find("label");
    return label != model_info.end() && label->is_array() &&
           std::find(label->begin(), label->end(), "single-turn") != label->end();
}

/// \brief the context length an entry is loaded with
/// \param model_info the catalog entry
/// \param ctx_length the --ctx-len the server was started with; negative when
///        it was started without one
/// \return the entry's default_context_length for a single-turn model or when
///         no --ctx-len was given, else ctx_length; 0 when the entry names no
///         default and one is needed. Either way no more than the entry's
///         optional max_context_length (a model whose weights leave no memory
///         for a larger KV cache on the machines it targets).
template <typename Json>
long long context_length_for(const Json& model_info, int ctx_length) {
    long long length = 0;
    if (ctx_length >= 0 && !is_single_turn(model_info)) {
        length = ctx_length;
    } else {
        const auto fixed = model_info.find("default_context_length");
        if (fixed != model_info.end() && fixed->is_number_integer()) {
            length = fixed->template get<long long>();
        }
    }
    const auto cap = model_info.find("max_context_length");
    if (cap != model_info.end() && cap->is_number_integer() && cap->template get<long long>() > 0) {
        length = std::min(length, cap->template get<long long>());
    }
    return length;
}

}  // namespace flm
