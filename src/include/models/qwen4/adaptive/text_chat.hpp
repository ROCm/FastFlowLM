/// \file text_chat.hpp
/// \brief Only the dedicated server needs this handoff; do not extend the shared engine ABI.
#pragma once

#include <functional>
#include <stop_token>
#include <string>
#include <utility>

struct chat_meta_info_t;
struct lm_uniform_input_t;

namespace flm::qwen4::adaptive {

class TextChat {
public:
    virtual ~TextChat() = default;
    // Safe for discovery while the exclusive owner is processing a turn.
    virtual bool generation_available() const noexcept = 0;
    // Configure synchronously, once, only after admitting the actual rendered
    // IDs and before touching the sampler. Only the live stop may outlast insert.
    virtual bool insert_text(chat_meta_info_t&, lm_uniform_input_t&, std::stop_token,
                             const std::function<void()>& configure) = 0;
#ifdef FLM_ADAPTIVE_STRIX_EXPERIMENT
    // After a successful insert: the IDs the decoder consumed, as count and
    // SHA-256 of their little-endian int32 values. Never the text.
    virtual std::pair<size_t, std::string> consumed_input() const = 0;
#endif
};

} // namespace flm::qwen4::adaptive
