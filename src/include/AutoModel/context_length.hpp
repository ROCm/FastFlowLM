/// \file context_length.hpp
/// \brief The context length a model is loaded with, decided in one place
/// \note Read by the loader (resolve_context_length in automodel.cpp) and by
///       the capability record that GET /v1/models reports
///       (model_list::capabilities_of), so the listing cannot name a context
///       the loader would not use.
#pragma once

#include <algorithm>

namespace flm {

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
