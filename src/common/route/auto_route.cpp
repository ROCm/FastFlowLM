/// \file auto_route.cpp
/// \brief Pure automatic model routing implementation for WP-41.
#include "route/auto_route.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace flm::route {

namespace {

constexpr double kSizeEps = 1e-9;

std::string utf8_truncate_bytes(const std::string& text, size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    size_t cut = max_bytes;
    // Step back over UTF-8 continuation bytes (10xxxxxx) to land on a codepoint boundary.
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    return text.substr(0, cut);
}

std::string extract_text_only(const ojson& message) {
    if (!message.is_object()) return {};
    const auto it = message.find("content");
    if (it == message.end() || it->is_null()) return {};
    if (it->is_string()) return it->get<std::string>();
    if (!it->is_array()) return {};
    std::string out;
    for (const auto& part : *it) {
        if (!part.is_object()) continue;
        const auto type = part.find("type");
        if (type != part.end() && type->is_string() && *type == "text") {
            const auto txt = part.find("text");
            if (txt != part.end() && txt->is_string()) {
                if (!out.empty()) out += '\n';
                out += txt->get<std::string>();
            }
        }
    }
    return out;
}

bool better_largest(const Candidate& a, const Candidate& b) {
    const bool a_known = a.parameter_size_b.has_value();
    const bool b_known = b.parameter_size_b.has_value();
    if (a_known != b_known) return a_known;
    if (a_known && b_known) {
        if (std::fabs(*a.parameter_size_b - *b.parameter_size_b) > kSizeEps) {
            return *a.parameter_size_b > *b.parameter_size_b;
        }
    }
    const bool a_gpu = a.device == "gpu";
    const bool b_gpu = b.device == "gpu";
    if (a_gpu != b_gpu) return a_gpu;
    return a.tag < b.tag;
}

bool better_smallest(const Candidate& a, const Candidate& b) {
    const bool a_known = a.parameter_size_b.has_value();
    const bool b_known = b.parameter_size_b.has_value();
    if (a_known != b_known) return a_known;
    if (a_known && b_known) {
        if (std::fabs(*a.parameter_size_b - *b.parameter_size_b) > kSizeEps) {
            return *a.parameter_size_b < *b.parameter_size_b;
        }
    }
    return a.tag < b.tag;
}

const Candidate* pick_largest(const std::vector<const Candidate*>& list) {
    const Candidate* best = nullptr;
    for (const Candidate* c : list) {
        if (!best || better_largest(*c, *best)) best = c;
    }
    return best;
}

const Candidate* pick_smallest(const std::vector<const Candidate*>& list) {
    const Candidate* best = nullptr;
    for (const Candidate* c : list) {
        if (!best || better_smallest(*c, *best)) best = c;
    }
    return best;
}

bool is_candidate_warm(const Candidate& c, const DeviceState& dev) {
    if (c.warm) return true;
    if (c.device == "npu" && !dev.warm_npu_tag.empty() && c.tag == dev.warm_npu_tag) return true;
    if (c.device == "gpu" && !dev.warm_gpu_tag.empty() && c.tag == dev.warm_gpu_tag) return true;
    return false;
}

bool is_candidate_default(const Candidate& c, const DeviceState& dev) {
    if (c.is_default) return true;
    return !dev.default_tag.empty() && c.tag == dev.default_tag;
}

bool is_candidate_idle(const Candidate& c, const DeviceState& dev) {
    if (dev.exclusive_busy) return false;
    if (c.device == "npu") return !dev.npu_busy;
    if (c.device == "gpu") return !dev.gpu_busy;
    return true;
}

// Reviewed WP-71 exact canonical tag lookup tables (scoped to native "flm" and "oga-hipep").
// 96 current aie2p + HiPEP tag aliases (9/26/14/32/15); the CPU catalog drift check enforces coverage.
constexpr std::array<std::string_view, 9> kTier0Tags = {
    "qwen3.8-mtp:27b", "qwen3.8-dflash2:27b", "qwen4:35b-a3b", "qwen4-lowmem:35b-a3b",
    "qwen4-dflash2:35b-a3b", "qwen4-lowmem-dflash2:35b-a3b", "qwen4-oga-hipep:35b-a3b",
    "qwen3.8-oga-hipep:27b", "qwen3.8-flash-next-oga-hipep:125b-a6b",
};

constexpr std::array<std::string_view, 26> kTier1Tags = {
    "minicpm5:15b-a2.5b", "inkling-2:mini", "inkling-2-dflash2:mini", "gemma4-it:12b",
    "gemma4-it:26b-a4b", "qwen3.5:9b", "qwen3.5-dflash2:9b", "ornith1.5:9b", "ornith1.5-dflash:9b",
    "qwen3.6-moe:35b-a3b", "qwen3.5-oga-hipep:9b",
    "qwen3.5-oga-hipep:35b-a3b", "qwen3.5-oga-hipep:122b-a10b", "qwen3.6-oga-hipep:27b",
    "qwen3.6-oga-hipep:35b-a3b", "gemma4-it-oga-hipep:12b", "gemma4-it-oga-hipep:26b-a4b",
    "laguna2.1-oga-hipep:33b-a3b", "laguna2.1-oga-hipep:118b-a8b",
    "nemotron3.5-lightning-oga-hipep:30b-a3b", "step3.5-flash-oga-hipep:196b-a11b",
    "flint1.1:40b-a2.5b", "minicpm-v-4.7-moe:35b-a3b", "muse-glimmer1.5:30b",
    "muse-glimmer1.5-dflash2:30b", "bonsai2.5:27b",
};

constexpr std::array<std::string_view, 14> kTier2Tags = {
    "gemma4-it:e4b", "nemotron3.5-bolt:e4b", "nemotron3.5-bolt-dflash:e4b", "gemma4-mtp:e4b",
    "llama3.1:8b", "deepseek-r1:8b", "deepseek-r1-0528:8b", "qwen3:8b", "gpt-oss:20b",
    "gpt-oss-sg:20b", "qwen2.5-it-oga-hipep:14b", "qwen2.5-coder-it-oga-hipep:14b",
    "gpt-oss-oga-hipep:120b", "bonsai:8b",
};

constexpr std::array<std::string_view, 33> kTier3Tags = {
    "exaone3.5:2.4b", "exaone3.5-q80:2.4b", "nanbeige4.1:3b","qwen3vl-it:4b", "gemma4-it:e2b", "qwen3.5:0.8b", "qwen3.5:2b",
    "qwen3.5:4b", "qwen3.5-dflash2:4b", "minicpm-v-4.7:1b", "minicpm-v-4.7-bf16:1b",
    "minicpm-v-4.7-q80:1b", "lfm2:1.2b", "lfm2:2.6b", "lfm2.5-it:1.2b", "lfm2.5-tk:2.6b", "lfm3:1.7b",
    "lfm3-dspark:1.7b", "lfm2.5-tk:1.2b", "phi4-mini-it:4b", "gemma3:1b", "gemma3:4b",
    "llama3.2:1b", "llama3.2:3b", "qwen3:0.6b", "qwen3:1.7b", "qwen3:4b", "qwen3-tk:4b",
    "qwen3-it:4b", "qwen2.5-it:3b", "qwen2.5vl-it:3b", "gemma3-oga-hipep:4b",
    "minicpm-v-4.7-oga-hipep:1b",
};

constexpr std::array<std::string_view, 15> kExcludedTags = {
    "hy-mt2-flash:1.8b", "hy-mt3-flash:1.8b", "hy-memory:30b-a3b", "qwen3vl-flash:4b",
    "nemotron3.5-bolt-dflash-flash:e4b", "gemma4e-mtp-flash:e4b", "gemma4e-flash:e2b",
    "gemma4e-flash:e4b", "minicpm-ocr:1.0",
    "lfm2-trans:2.6b", "translategemma:4b", "medgemma:4b", "medgemma1.5:4b",
    "sweep-next-edit:0.5b", "sweep-next-edit:1.5b",
};

template <size_t N>
bool tag_in_list(std::string_view tag, const std::array<std::string_view, N>& list) {
    return std::find(list.begin(), list.end(), tag) != list.end();
}

// Keep Core/dev04 pools (including mixed core + oga-hipep) on legacy ordering so unreviewed
// core packages are never ranked behind Tier 3 oga-hipep entries.
bool pool_uses_capability_policy(const std::vector<Candidate>& eligible) {
    bool has_scoped = false;
    for (const auto& c : eligible) {
        if (c.backend == "core") return false;
        if (is_capability_ranked_backend(c.backend)) has_scoped = true;
    }
    return has_scoped;
}

int tier_priority(CapabilityTier tier, RequestClass cls) {
    const int t = static_cast<int>(tier);
    return (cls == RequestClass::Fast && t <= 3) ? (3 - t) : t;
}

bool better_capability(const Candidate& a, const Candidate& b,
                       RequestClass cls, const DeviceState& dev, bool preserve_warm) {
    const int pa = tier_priority(capability_tier_for(a.tag, a.backend), cls);
    const int pb = tier_priority(capability_tier_for(b.tag, b.backend), cls);
    if (pa != pb) return pa < pb;
    if (cls != RequestClass::Fast && a.context_length != b.context_length) {
        return a.context_length > b.context_length;
    }
    const bool a_idle = is_candidate_idle(a, dev);
    const bool b_idle = is_candidate_idle(b, dev);
    const bool a_warm = is_candidate_warm(a, dev);
    const bool b_warm = is_candidate_warm(b, dev);

    if (preserve_warm) {
        if (a_warm != b_warm) return a_warm;
        if (a_idle != b_idle) return a_idle;
    } else {
        if (a_idle != b_idle) return a_idle;
        if (a_warm != b_warm) return a_warm;
    }
    return a.tag < b.tag;
}

const Candidate* choose_capability_winner(RequestClass cls,
                                          const std::vector<Candidate>& eligible,
                                          const DeviceState& dev,
                                          bool preserve_warm) {
    const Candidate* best = nullptr;
    for (const auto& c : eligible) {
        if (!best || better_capability(c, *best, cls, dev, preserve_warm)) {
            best = &c;
        }
    }
    return best;
}

std::string join_strings(const std::vector<std::string>& items, std::string_view sep) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += sep;
        out += items[i];
    }
    return out;
}

}  // namespace

std::optional<double> parse_parameter_size(std::string_view raw) {
    size_t i = 0;
    while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
    if (i >= raw.size()) return std::nullopt;
    if (!std::isdigit(static_cast<unsigned char>(raw[i])) && raw[i] != '.') return std::nullopt;

    size_t num_start = i;
    bool saw_digit = false;
    bool saw_dot = false;
    while (i < raw.size()) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (std::isdigit(c)) {
            saw_digit = true;
            ++i;
        } else if (c == '.' && !saw_dot) {
            saw_dot = true;
            ++i;
        } else {
            break;
        }
    }
    if (!saw_digit || i >= raw.size()) return std::nullopt;

    const char unit = static_cast<char>(std::toupper(static_cast<unsigned char>(raw[i])));
    double scale = 0.0;
    if (unit == 'B') scale = 1.0;
    else if (unit == 'M') scale = 1e-3;
    else if (unit == 'K') scale = 1e-6;
    else if (unit == 'T') scale = 1e3;
    else return std::nullopt;

    const std::string num_str(raw.substr(num_start, i - num_start));
    char* end_ptr = nullptr;
    const double value = std::strtod(num_str.c_str(), &end_ptr);
    if (end_ptr == num_str.c_str() || !std::isfinite(value) || value <= 0.0) return std::nullopt;
    const double billions = value * scale;
    if (!std::isfinite(billions) || billions <= 0.0) return std::nullopt;
    return billions;
}

CapabilityTier capability_tier_for(std::string_view tag, std::string_view backend) {
    if (!is_capability_ranked_backend(backend)) return CapabilityTier::Unranked;
    if (tag_in_list(tag, kExcludedTags)) return CapabilityTier::Excluded;
    if (tag_in_list(tag, kTier0Tags)) return CapabilityTier::Tier0;
    if (tag_in_list(tag, kTier1Tags)) return CapabilityTier::Tier1;
    if (tag_in_list(tag, kTier2Tags)) return CapabilityTier::Tier2;
    if (tag_in_list(tag, kTier3Tags)) return CapabilityTier::Tier3;
    return CapabilityTier::Unranked;
}

RequestClass classify_request(const RequestSignals& signals,
                              const std::optional<DecisionAnswer>& decision) {
    if (signals.has_forced_tool_choice || signals.has_tool_history) {
        return RequestClass::Agent;
    }
    if (decision.has_value()) {
        if (decision->difficulty == Difficulty::Hard) {
            return RequestClass::Demanding;
        }
        const bool can_fast =
            !signals.stream &&
            !signals.has_image && !signals.has_audio && !signals.has_tools &&
            !signals.requires_multi_turn && !signals.has_tool_history && !signals.has_history;
        if (can_fast && decision->difficulty == Difficulty::Easy && decision->background) {
            return RequestClass::Fast;
        }
    }
    return RequestClass::ReliableDefault;
}

RequestSignals extract_request_signals(const ojson& request, bool tools_effective,
                                       bool needs_manual_thinking_budget) {
    RequestSignals sig;
    sig.needs_manual_thinking_budget = needs_manual_thinking_budget;
    if (!request.is_object()) return sig;

    if (const auto st = request.find("stream"); st != request.end() && st->is_boolean()) {
        sig.stream = st->get<bool>();
    }
    if (const auto continuation = request.find("continue_final_message");
        continuation != request.end() && continuation->is_boolean()) {
        sig.needs_continue_final = continuation->get<bool>();
        sig.requires_multi_turn = sig.needs_continue_final;
    }
    if (const auto lp = request.find("logprobs"); lp != request.end() && lp->is_boolean() && lp->get<bool>()) {
        sig.needs_logprobs = true;
    }
    if (const auto tlp = request.find("top_logprobs"); tlp != request.end() && !tlp->is_null()) {
        sig.needs_logprobs = true;
    }
    sig.has_tools = tools_effective;
    if (tools_effective) {
        if (const auto tc = request.find("tool_choice"); tc != request.end() && !tc->is_null()) {
            if (tc->is_string() && *tc == "required") {
                sig.has_forced_tool_choice = true;
            } else if (tc->is_object() && tc->contains("type") && (*tc)["type"].is_string() &&
                       (*tc)["type"] == "function") {
                sig.has_forced_tool_choice = true;
            }
        }
    }

    size_t ascii_bytes = 0;
    size_t non_ascii_bytes = 0;
    auto count_utf8 = [&](std::string_view s) {
        for (unsigned char ch : s) {
            if (ch < 0x80) ++ascii_bytes;
            else ++non_ascii_bytes;
        }
    };
    size_t message_count = 0;
    size_t user_turn_count = 0;
    size_t image_count = 0;
    size_t audio_count = 0;

    if (const auto msgs = request.find("messages"); msgs != request.end() && msgs->is_array()) {
        sig.tool_images = flm::chat::tool_image_request(*msgs).layout();
        message_count = msgs->size();
        for (const auto& msg : *msgs) {
            if (!msg.is_object()) continue;
            const std::string role = (msg.contains("role") && msg["role"].is_string())
                ? msg["role"].get<std::string>() : std::string();
            if (role == "user") ++user_turn_count;
            if (role == "tool" || role == "function") sig.has_tool_history = true;
            sig.requires_multi_turn = sig.requires_multi_turn || role == "assistant";
            const bool is_sys = (role == "system" || role == "developer");

            const auto content = msg.find("content");
            if (content != msg.end() && content->is_string()) {
                const auto& s = content->get_ref<const std::string&>();
                count_utf8(s);
                if (is_sys && !s.empty()) sig.has_system = true;
            } else if (content != msg.end() && content->is_array()) {
                for (const auto& part : *content) {
                    if (!part.is_object()) continue;
                    const auto type_it = part.find("type");
                    const std::string type = (type_it != part.end() && type_it->is_string())
                        ? type_it->get<std::string>() : std::string();
                    if (type == "text") {
                        const auto txt = part.find("text");
                        if (txt != part.end() && txt->is_string()) {
                            const auto& s = txt->get_ref<const std::string&>();
                            count_utf8(s);
                            if (is_sys && !s.empty()) sig.has_system = true;
                        }
                    } else if (type == "image_url") {
                        sig.has_image = true;
                        ++image_count;
                    } else if (type == "image_raw") {
                        sig.has_image = true;
                        sig.has_raw_image = true;
                        ++image_count;
                    } else if (type == "input_audio") {
                        sig.has_audio = true;
                        ++audio_count;
                    }
                }
            }

            if (const auto imgs = msg.find("images"); imgs != msg.end() && imgs->is_array() && !imgs->empty()) {
                sig.has_image = true;
                image_count += imgs->size();
            }
            if (const auto auds = msg.find("audios"); auds != msg.end() && auds->is_array() && !auds->empty()) {
                sig.has_audio = true;
                audio_count += auds->size();
            }
            if (const auto calls = msg.find("tool_calls"); calls != msg.end() && calls->is_array() && !calls->empty()) {
                sig.has_tool_history = true;
                count_utf8(calls->dump());
            }
        }
    }
    sig.has_history = sig.requires_multi_turn || sig.has_tool_history || (user_turn_count > 1);

    if (tools_effective) {
        if (const auto tools = request.find("tools"); tools != request.end() && tools->is_array() && !tools->empty()) {
            count_utf8(tools->dump());
        }
    }

    // Bounded prompt token estimate: ASCII ~4 bytes/token, non-ASCII UTF-8 ~2 bytes/token (CJK ~1.5 tok/char),
    // plus framing and modest media placeholders. Pure ASCII matches the legacy (bytes+3)/4 formula exactly.
    const long long text_tokens =
        static_cast<long long>((ascii_bytes + 3) / 4) + static_cast<long long>((non_ascii_bytes + 1) / 2);
    const long long text_tokens_min = static_cast<long long>((ascii_bytes + non_ascii_bytes + 3) / 4);
    const long long framing_tokens = static_cast<long long>(message_count * 4);
    const long long media_tokens = static_cast<long long>(image_count * 256 + audio_count * 128);
    sig.estimated_prompt_tokens = text_tokens + framing_tokens + media_tokens;
    sig.estimated_prompt_tokens_min = text_tokens_min + framing_tokens + media_tokens;
    sig.prompt_tokens_exact = false;

    auto read_budget_key = [&](const char* key, bool& present) -> std::optional<long long> {
        const auto it = request.find(key);
        if (it == request.end() || it->is_null()) {
            present = false;
            return std::nullopt;
        }
        present = true;
        if (it->is_number_integer()) {
            const long long v = it->get<long long>();
            if (v > 0) return v;
        }
        return std::nullopt;
    };
    bool has_max_tokens = false;
    if (auto budget = read_budget_key("max_tokens", has_max_tokens)) {
        sig.requested_output_tokens = budget;
    } else if (!has_max_tokens) {
        bool has_comp = false;
        if (auto comp_budget = read_budget_key("max_completion_tokens", has_comp)) {
            sig.requested_output_tokens = comp_budget;
        }
    }
    return sig;
}

std::string build_d3_state(const ojson& messages, int max_tokens) {
    if (!messages.is_array()) return {};
    std::string system_text;
    std::string last_user_text;

    for (const auto& msg : messages) {
        if (!msg.is_object()) continue;
        const std::string role = (msg.contains("role") && msg["role"].is_string())
            ? msg["role"].get<std::string>() : std::string();
        const std::string text = extract_text_only(msg);
        if (role == "system" || role == "developer") {
            if (!text.empty()) {
                if (!system_text.empty()) system_text += '\n';
                system_text += text;
            }
        } else if (role == "user") {
            // Overwrite even when textless so a textless last user turn never leaks
            // earlier assistant/tool text or silently substitutes a prior user turn.
            last_user_text = text;
        }
    }

    // Reserve ~160 tokens for d3's template and question definitions inside the budget.
    const int state_tokens = max_tokens > 192 ? (max_tokens - 160) : std::max(1, max_tokens);
    const size_t max_bytes = static_cast<size_t>(state_tokens) * 4;

    constexpr std::string_view kSysPrefix = "System: ";
    constexpr std::string_view kUsrPrefix = "User: ";

    if (system_text.empty() && last_user_text.empty()) {
        return {};
    }
    if (system_text.empty()) {
        return utf8_truncate_bytes(std::string(kUsrPrefix) + last_user_text, max_bytes);
    }
    if (last_user_text.empty()) {
        return utf8_truncate_bytes(std::string(kSysPrefix) + system_text, max_bytes);
    }

    const size_t sys_overhead = kSysPrefix.size() + 1;  // "System: " + '\n'
    const size_t usr_overhead = kUsrPrefix.size();      // "User: "
    const size_t sys_needed = sys_overhead + system_text.size();
    const size_t usr_needed = usr_overhead + last_user_text.size();

    // Keep existing short inputs byte-identical.
    if (sys_needed <= max_bytes && usr_needed <= max_bytes - sys_needed) {
        std::string combined;
        combined.reserve(sys_needed + usr_needed);
        combined += kSysPrefix;
        combined += system_text;
        combined += '\n';
        combined += kUsrPrefix;
        combined += last_user_text;
        return combined;
    }

    // Over budget: prioritize last_user_text (reserving at least 3/4 of the overall budget
    // for the user section when both exceed budget) so a long system/developer prompt never
    // drops the last user turn while keeping UTF-8 codepoints and overall budget intact.
    const size_t min_usr_section = (max_bytes * 3 + 3) / 4;
    const size_t spare_after_sys = max_bytes > sys_needed ? (max_bytes - sys_needed) : size_t{0};
    const size_t usr_budget = std::min(usr_needed, std::max(min_usr_section, spare_after_sys));
    if (usr_budget <= usr_overhead) {
        return utf8_truncate_bytes(std::string(kUsrPrefix) + last_user_text, max_bytes);
    }
    const std::string usr_trunc = utf8_truncate_bytes(last_user_text, usr_budget - usr_overhead);
    if (usr_trunc.empty()) {
        return utf8_truncate_bytes(std::string(kUsrPrefix) + last_user_text, max_bytes);
    }

    const size_t used_usr = usr_overhead + usr_trunc.size();
    const size_t sys_budget = max_bytes > used_usr ? (max_bytes - used_usr) : size_t{0};
    if (sys_budget <= sys_overhead) {
        return utf8_truncate_bytes(std::string(kUsrPrefix) + last_user_text, max_bytes);
    }
    const std::string sys_trunc = utf8_truncate_bytes(system_text, sys_budget - sys_overhead);
    if (sys_trunc.empty()) {
        return utf8_truncate_bytes(std::string(kUsrPrefix) + last_user_text, max_bytes);
    }

    std::string combined;
    combined.reserve(sys_overhead + sys_trunc.size() + used_usr);
    combined += kSysPrefix;
    combined += sys_trunc;
    combined += '\n';
    combined += kUsrPrefix;
    combined += usr_trunc;
    return combined;
}

ojson build_d3_request(const std::string& state) {
    return ojson{
        {"state", state},
        {"questions", {
            {"difficulty", {
                {"type", "choice"},
                {"instructions", kDifficultyInstructions},
                {"criteria", {
                    {"easy", kDifficultyEasy},
                    {"medium", kDifficultyMedium},
                    {"hard", kDifficultyHard},
                }},
            }},
            {"background", {
                {"type", "noul"},
                {"instructions", kBackgroundInstructions},
            }},
        }},
    };
}

bool parse_d3_decision(int http_status, const ojson& body, double background_threshold,
                       DecisionAnswer& out, std::string& error_reason) {
    error_reason.clear();
    if (http_status != 200) {
        error_reason = "d3_http_error";
        return false;
    }
    if (!body.is_object() || !body.contains("answers") || !body["answers"].is_object()) {
        error_reason = "d3_invalid_answer";
        return false;
    }
    const auto& answers = body["answers"];
    const auto diff_it = answers.find("difficulty");
    const auto bg_it = answers.find("background");
    if (diff_it == answers.end() || !diff_it->is_object() ||
        bg_it == answers.end() || !bg_it->is_object()) {
        error_reason = "d3_missing_answer";
        return false;
    }
    if (diff_it->contains("error") || bg_it->contains("error")) {
        error_reason = "d3_question_error";
        return false;
    }

    const auto choice_it = diff_it->find("choice");
    if (choice_it == diff_it->end() || !choice_it->is_string()) {
        error_reason = "d3_invalid_answer";
        return false;
    }
    const std::string& choice = choice_it->get_ref<const std::string&>();
    Difficulty parsed_diff;
    if (choice == "easy") parsed_diff = Difficulty::Easy;
    else if (choice == "medium") parsed_diff = Difficulty::Medium;
    else if (choice == "hard") parsed_diff = Difficulty::Hard;
    else {
        error_reason = "d3_invalid_answer";
        return false;
    }

    double conf = 0.0;
    const auto conf_it = diff_it->find("confidence");
    if (conf_it == diff_it->end() || !conf_it->is_number()) {
        error_reason = "d3_invalid_answer";
        return false;
    }
    conf = conf_it->get<double>();
    if (!std::isfinite(conf) || conf < 0.0 || conf > 1.0) {
        error_reason = "d3_invalid_answer";
        return false;
    }

    const auto noul_it = bg_it->find("noul");
    if (noul_it == bg_it->end() || !noul_it->is_number()) {
        error_reason = "d3_invalid_answer";
        return false;
    }
    const double noul = noul_it->get<double>();
    if (!std::isfinite(noul) || noul < 0.0 || noul > 1.0) {
        error_reason = "d3_invalid_answer";
        return false;
    }

    out.difficulty = parsed_diff;
    out.difficulty_confidence = conf;
    out.background_score = noul;
    out.background = noul >= background_threshold;
    return true;
}

AutoCapabilities aggregate_auto_capabilities(const std::vector<Candidate>& candidates) {
    AutoCapabilities agg;
    bool first = true;
    for (const auto& c : candidates) {
        if (!c.completion || !c.installed || is_auto_pool_excluded(c)) continue;
        if (first) {
            agg.completion = true;
            agg.thinking = c.thinking;
            first = false;
        } else {
            agg.thinking = agg.thinking && c.thinking;
        }
        agg.tools = agg.tools || c.tools;
        agg.vision = agg.vision || c.vision;
        agg.audio = agg.audio || c.audio;
        if (c.context_length > agg.context_length) {
            agg.context_length = c.context_length;
        }
    }
    return agg;
}

bool filter_candidates(const RequestSignals& signals, const std::vector<Candidate>& all_candidates,
                       std::vector<Candidate>& eligible, std::vector<CandidateEvaluation>& evaluations,
                       std::string& error_message, bool exclude_auto_ineligible,
                       int* error_status_out, std::vector<std::string>* warnings_out,
                       const std::vector<std::string>& excluded_installed_tags) {
    eligible.clear();
    evaluations.clear();
    error_message.clear();
    if (error_status_out) *error_status_out = 404;
    if (warnings_out) warnings_out->clear();

    std::vector<std::string> considered_tags;
    bool missing_vision = false;
    bool missing_raw_image = false;
    bool missing_audio = false;
    bool missing_tools = false;
    bool missing_multi_turn = false;
    bool missing_continue_final = false;
    bool missing_logprobs = false;
    bool missing_context = false;
    bool missing_prompt_incompatible = false;
    bool blocked_by_hot_context = false;
    bool blocked_by_context_limit = false;
    std::string first_hot_context_detail;
    std::string first_context_limit_detail;
    bool any_exact_context_miss = false;
    std::string exact_miss_detail;
    bool any_estimated_context_miss = false;
    const long long req_out = signals.requested_output_tokens.value_or(0);
    const bool has_uncertain_non_ascii_estimate =
        signals.estimated_prompt_tokens_min > 0 &&
        signals.estimated_prompt_tokens_min < signals.estimated_prompt_tokens;

    struct UncertainPassCandidate {
        Candidate candidate;
        size_t eval_index = 0;
        bool fits_output = true;
    };
    std::vector<UncertainPassCandidate> estimated_uncertain_misses;
    std::vector<size_t> eligible_eval_indices;
    std::vector<bool> eligible_fits_output;

    for (const auto& c : all_candidates) {
        if (!c.completion || !c.installed) continue;
        if (exclude_auto_ineligible && is_auto_pool_excluded(c)) continue;
        considered_tags.push_back(c.tag);

        std::vector<std::string> deficits;
        if (signals.tool_images > c.tool_images)
            deficits.push_back(signals.tool_images == flm::chat::ToolImageLayout::ordered ? "ordered_tool_images" : "tool_images");
        if (signals.has_image && !c.vision) {
            deficits.push_back("vision");
            missing_vision = true;
        }
        if (signals.has_raw_image && !c.supports_raw_image) {
            deficits.push_back("raw_rgb8_image");
            missing_raw_image = true;
        }
        if (signals.has_audio && !c.audio) {
            deficits.push_back("audio");
            missing_audio = true;
        }
        if (signals.has_tools && !c.tools) {
            deficits.push_back("tools");
            missing_tools = true;
        }
        if (c.single_turn && signals.requires_multi_turn) {
            deficits.push_back("multi_turn");
            missing_multi_turn = true;
        }
        if (signals.needs_continue_final && !c.supports_continue_final) {
            deficits.push_back("continue_final_message");
            missing_continue_final = true;
        }
        if (signals.needs_logprobs && !c.supports_logprobs) {
            deficits.push_back("logprobs");
            missing_logprobs = true;
        }

        bool fits_output = true;
        if (req_out > 0 && c.max_output_tokens > 0 && req_out > c.max_output_tokens) {
            fits_output = false;
        }

        ContextCheckSource ctx_source = ContextCheckSource::Estimated;
        std::optional<long long> eval_prompt_tokens;
        std::optional<long long> eval_max_output_tokens;
        bool ctx_ok = true;
        bool handled_context = false;
        bool uncertain_estimate_miss = false;
        if (c.context_fit.has_value()) {
            const auto& fit = *c.context_fit;
            ctx_source = fit.source;
            if (!fit.rejection_deficit.empty()) {
                deficits.push_back(fit.rejection_deficit);
                if (fit.rejection_deficit == "continue_final_message") {
                    missing_continue_final = true;
                } else {
                    missing_prompt_incompatible = true;
                }
                handled_context = true;
            } else if (fit.source == ContextCheckSource::Exact) {
                eval_prompt_tokens = fit.prompt_tokens;
                eval_max_output_tokens = fit.max_output_tokens;
                if (fit.max_output_tokens.has_value()) {
                    const OutputBudget budget = resolve_output_budget(
                        *fit.max_output_tokens, c.max_output_tokens,
                        req_out > 0 ? std::optional<long long>(req_out) : std::nullopt);
                    ctx_ok = budget.effective_limit > 0;
                    if (budget.capped) fits_output = false;
                } else if (c.context_length > 0 && fit.prompt_tokens.has_value()) {
                    const long long avail = c.context_length - *fit.prompt_tokens;
                    const OutputBudget budget = resolve_output_budget(
                        avail, c.max_output_tokens,
                        req_out > 0 ? std::optional<long long>(req_out) : std::nullopt);
                    ctx_ok = budget.effective_limit > 0;
                    if (budget.capped) fits_output = false;
                }
                if (!ctx_ok) {
                    any_exact_context_miss = true;
                    if (exact_miss_detail.empty() && fit.prompt_tokens.has_value() && c.context_length > 0) {
                        exact_miss_detail = c.tag + " rendered " + std::to_string(*fit.prompt_tokens) +
                                            " tokens vs window " + std::to_string(c.context_length);
                    }
                }
                handled_context = true;
            }
        }
        if (!handled_context && c.context_length > 0) {
            const bool custom_prompt_est =
                c.context_fit.has_value() && c.context_fit->prompt_tokens.has_value() &&
                *c.context_fit->prompt_tokens != signals.estimated_prompt_tokens;
            const long long est_prompt = custom_prompt_est
                ? *c.context_fit->prompt_tokens
                : signals.estimated_prompt_tokens;
            const long long est_cap = c.context_length > 1 ? (c.context_length - 1) : c.context_length;
            ctx_ok = est_prompt < est_cap;
            if (ctx_ok && req_out > 0) {
                const OutputBudget budget = resolve_output_budget(
                    est_cap - est_prompt, c.max_output_tokens, req_out);
                if (budget.capped) fits_output = false;
            }
            if (!ctx_ok) {
                any_estimated_context_miss = true;
                // Borderline non-ASCII cold heuristic: if the optimistic byte/4 floor still fits,
                // keep this candidate as a Tier-1 passthrough in case no larger peer passes.
                if (!custom_prompt_est && has_uncertain_non_ascii_estimate &&
                    deficits.empty() && signals.estimated_prompt_tokens_min < est_cap) {
                    uncertain_estimate_miss = true;
                    if (req_out > 0 && req_out > (est_cap - signals.estimated_prompt_tokens_min)) {
                        fits_output = false;
                    }
                }
            }
        }
        if (!ctx_ok) {
            deficits.push_back("context_length");
            missing_context = true;
        }

        const bool residency_blocked = !c.warm && !c.residency_block_reason.empty();
        if (residency_blocked) {
            if (c.residency_block_reason == "context_limit") {
                blocked_by_context_limit = true;
                if (first_context_limit_detail.empty() && !c.residency_block_detail.empty()) {
                    first_context_limit_detail = c.residency_block_detail;
                }
            } else if (deficits.empty() || uncertain_estimate_miss) {
                // only a model that could serve the request is held back by the protection
                blocked_by_hot_context = true;
                if (first_hot_context_detail.empty() && !c.residency_block_detail.empty()) {
                    first_hot_context_detail = c.residency_block_detail;
                }
            }
        }

        CandidateEvaluation ev;
        ev.tag = c.tag;
        ev.device = c.device;
        ev.backend = c.backend;
        ev.parameter_size = c.parameter_size_raw;
        ev.context_length = c.context_length;
        ev.warm = c.warm;
        ev.eligible = deficits.empty() && !residency_blocked;
        ev.context_source = ctx_source;
        ev.prompt_tokens = eval_prompt_tokens;
        ev.max_output_tokens = eval_max_output_tokens;
        if (!deficits.empty()) {
            ev.rejected_reason = "missing:" + join_strings(deficits, ",");
        } else if (residency_blocked) {
            ev.rejected_reason = "residency:" + c.residency_block_reason;
        }
        const size_t ev_idx = evaluations.size();
        evaluations.push_back(std::move(ev));

        if (deficits.empty() && !residency_blocked) {
            eligible.push_back(c);
            eligible_eval_indices.push_back(ev_idx);
            eligible_fits_output.push_back(fits_output);
        } else if (uncertain_estimate_miss && !residency_blocked) {
            estimated_uncertain_misses.push_back({c, ev_idx, fits_output});
        }
    }

    // Tier-1A (Auto only, when warnings_out != nullptr): If all otherwise-capable candidates missed
    // ONLY on a rough non-ASCII cold estimate whose byte/4 floor still fits, pass the largest-window
    // candidate(s) through with a warning so exact tokenization decides.
    if (eligible.empty() && warnings_out != nullptr && !estimated_uncertain_misses.empty()) {
        long long max_ctx = 0;
        for (const auto& item : estimated_uncertain_misses) {
            if (item.candidate.context_length > max_ctx) max_ctx = item.candidate.context_length;
        }
        std::string first_tag;
        for (const auto& item : estimated_uncertain_misses) {
            if (item.candidate.context_length == max_ctx) {
                if (first_tag.empty()) first_tag = item.candidate.tag;
                eligible.push_back(item.candidate);
                eligible_eval_indices.push_back(item.eval_index);
                eligible_fits_output.push_back(item.fits_output);
                evaluations[item.eval_index].eligible = true;
                evaluations[item.eval_index].rejected_reason.clear();
            }
        }
        if (warnings_out) {
            warnings_out->push_back(
                "context_estimate_uncertain: rough non-ASCII prompt estimate (~" +
                std::to_string(signals.estimated_prompt_tokens) + " tokens) exceeds " +
                first_tag + " window (" + std::to_string(max_ctx) + "); verifying exact prompt length");
        }
    }

    // Tier-1B: Anthropic thinking.budget_tokens prefers Qwen3 NPU when installed; otherwise keeps
    // working (preferring thinking-capable models) so a 1-model install never 400/404s.
    if (!eligible.empty() && signals.needs_manual_thinking_budget) {
        std::vector<Candidate> budget_supported;
        std::vector<size_t> budget_indices;
        std::vector<bool> budget_fits;
        for (size_t i = 0; i < eligible.size(); ++i) {
            if (eligible[i].supports_manual_thinking_budget) {
                budget_supported.push_back(eligible[i]);
                budget_indices.push_back(eligible_eval_indices[i]);
                budget_fits.push_back(eligible_fits_output[i]);
            }
        }
        if (!budget_supported.empty()) {
            for (size_t i = 0; i < eligible.size(); ++i) {
                if (!eligible[i].supports_manual_thinking_budget) {
                    evaluations[eligible_eval_indices[i]].eligible = false;
                    evaluations[eligible_eval_indices[i]].rejected_reason = "missing:manual_thinking_budget";
                }
            }
            eligible = std::move(budget_supported);
            eligible_eval_indices = std::move(budget_indices);
            eligible_fits_output = std::move(budget_fits);
        } else {
            std::vector<Candidate> thinking_capable;
            std::vector<size_t> thinking_indices;
            std::vector<bool> thinking_fits;
            for (size_t i = 0; i < eligible.size(); ++i) {
                if (eligible[i].thinking) {
                    thinking_capable.push_back(eligible[i]);
                    thinking_indices.push_back(eligible_eval_indices[i]);
                    thinking_fits.push_back(eligible_fits_output[i]);
                }
            }
            if (!thinking_capable.empty()) {
                for (size_t i = 0; i < eligible.size(); ++i) {
                    if (!eligible[i].thinking) {
                        evaluations[eligible_eval_indices[i]].eligible = false;
                        evaluations[eligible_eval_indices[i]].rejected_reason = "missing:thinking";
                    }
                }
                eligible = std::move(thinking_capable);
                eligible_eval_indices = std::move(thinking_indices);
                eligible_fits_output = std::move(thinking_fits);
            }
        }
    }

    // Tier-1C: Prefer unblocked candidates that fit the full requested output budget without
    // truncation. When every eligible candidate would clamp max_tokens, keep them all so Auto
    // matches named-model clamping (HTTP 200, finish_reason="length") instead of failing with 400.
    if (!eligible.empty() && req_out > 0) {
        std::vector<Candidate> full_fit;
        std::vector<size_t> full_fit_indices;
        for (size_t i = 0; i < eligible.size(); ++i) {
            if (eligible_fits_output[i]) {
                full_fit.push_back(eligible[i]);
                full_fit_indices.push_back(eligible_eval_indices[i]);
            }
        }
        if (!full_fit.empty() && full_fit.size() < eligible.size()) {
            for (size_t i = 0; i < eligible.size(); ++i) {
                if (!eligible_fits_output[i]) {
                    evaluations[eligible_eval_indices[i]].eligible = false;
                    evaluations[eligible_eval_indices[i]].rejected_reason = "output_capped";
                }
            }
            eligible = std::move(full_fit);
            eligible_eval_indices = std::move(full_fit_indices);
        }
    }

    if (!eligible.empty()) return true;

    std::sort(considered_tags.begin(), considered_tags.end());
    const bool has_usable_chat_models = !considered_tags.empty();
    if (error_status_out) {
        *error_status_out = has_usable_chat_models ? 400 : 404;
    }

    std::ostringstream os;
    std::vector<std::string> reqs;
    if (signals.tool_images != flm::chat::ToolImageLayout::none)
        reqs.push_back(signals.tool_images == flm::chat::ToolImageLayout::ordered ? "ordered tool images" : "tool images");
    if (signals.has_image && missing_vision) reqs.push_back("vision/image");
    if (signals.has_raw_image && missing_raw_image) reqs.push_back("raw_rgb8_image");
    if (signals.has_audio && missing_audio) reqs.push_back("audio");
    if (signals.has_tools && missing_tools) reqs.push_back("tools");
    if (missing_multi_turn) reqs.push_back("multi-turn chat (assistant history or continue_final_message)");
    if (missing_continue_final) reqs.push_back("continue_final_message");
    if (missing_logprobs) reqs.push_back("logprobs");
    if (missing_prompt_incompatible) reqs.push_back("compatible prompt tokens");
    if (missing_context) {
        if (any_exact_context_miss && !any_estimated_context_miss) {
            reqs.push_back(exact_miss_detail.empty()
                ? std::string("context capacity for rendered prompt")
                : ("context capacity (" + exact_miss_detail + ")"));
        } else {
            reqs.push_back("context >= " + std::to_string(signals.estimated_prompt_tokens) + " estimated tokens");
        }
    }

    if (has_usable_chat_models) {
        os << "No installed eligible chat model can serve this 'auto' request";
        if (!reqs.empty()) {
            os << " (required on a single model: " << join_strings(reqs, ", ") << ")";
        }
        std::vector<std::string> reasons;
        // The protection is named also next to a missing feature: it holds back the model that has the feature.
        if (blocked_by_hot_context) {
            reasons.push_back("eviction blocked by hot-context protection" +
                              (first_hot_context_detail.empty() ? std::string() : ": " + first_hot_context_detail));
        }
        if (blocked_by_context_limit && reqs.empty()) {
            reasons.push_back("context limit exceeded" +
                              (first_context_limit_detail.empty() ? std::string() : ": " + first_context_limit_detail));
        }
        if (!reasons.empty()) os << " (" << join_strings(reasons, "; ") << ")";
        os << "; locally considered: " << join_strings(considered_tags, ", ")
           << ". Check installed models with 'flm list --filter installed' or adjust the request.";
    } else {
        os << "No installed eligible chat model can serve this 'auto' request "
              "(no locally installed chat models match the active allowlist/backend)";
        if (!excluded_installed_tags.empty()) {
            std::vector<std::string> sorted_excl = excluded_installed_tags;
            std::sort(sorted_excl.begin(), sorted_excl.end());
            os << "; excluded specialized/single-turn installed models: " << join_strings(sorted_excl, ", ");
        }
        os << "; locally considered: none. Install a chat model with 'flm pull' (see 'flm list').";
    }
    error_message = os.str();
    return false;
}

namespace {

std::pair<std::string, std::string> choose_from_eligible(
    const RequestSignals& signals,
    bool is_hard,
    bool is_background,
    const std::vector<Candidate>& eligible,
    const DeviceState& device_state) {
    std::vector<const Candidate*> all_ptrs;
    std::vector<const Candidate*> npu_ptrs;
    std::vector<const Candidate*> gpu_ptrs;
    std::vector<const Candidate*> warm_npu_ptrs;
    std::vector<const Candidate*> warm_gpu_ptrs;
    const Candidate* warm_default = nullptr;

    all_ptrs.reserve(eligible.size());
    for (const auto& c : eligible) {
        all_ptrs.push_back(&c);
        const bool warm = is_candidate_warm(c, device_state);
        if (c.device == "npu") {
            npu_ptrs.push_back(&c);
            if (warm) warm_npu_ptrs.push_back(&c);
        } else if (c.device == "gpu") {
            gpu_ptrs.push_back(&c);
            if (warm) warm_gpu_ptrs.push_back(&c);
        }
        if (warm && is_candidate_default(c, device_state)) {
            if (!warm_default || c.tag < warm_default->tag) warm_default = &c;
        }
    }

    const Candidate* warm_idle_gpu =
        (!device_state.gpu_busy && !device_state.exclusive_busy && !warm_gpu_ptrs.empty())
            ? pick_smallest(warm_gpu_ptrs) : nullptr;
    const Candidate* warm_idle_npu =
        (!device_state.npu_busy && !device_state.exclusive_busy && !warm_npu_ptrs.empty())
            ? pick_smallest(warm_npu_ptrs) : nullptr;

    // Busy-device bypass to an eligible warm idle peer takes precedence over difficulty/background
    // tiering so a request with tools or a long prompt uses the idle accelerator immediately
    // instead of queueing behind the busy device.
    if (device_state.npu_busy && warm_idle_gpu) {
        return {warm_idle_gpu->tag, is_background ? "background-gpu-busy-npu" : "busy-npu-gpu-bypass"};
    }
    if (device_state.gpu_busy && warm_idle_npu) {
        return {warm_idle_npu->tag, "busy-gpu-npu-bypass"};
    }

    if (is_hard) {
        return {pick_largest(all_ptrs)->tag, "hard-largest"};
    }

    if (is_background) {
        // Do not reload another model for a non-hard preference when only one eligible chat record is warm.
        if (warm_npu_ptrs.size() + warm_gpu_ptrs.size() == 1) {
            const Candidate* sole_warm = !warm_npu_ptrs.empty() ? warm_npu_ptrs[0] : warm_gpu_ptrs[0];
            return {sole_warm->tag, "warm-default"};
        }
        if (!npu_ptrs.empty()) {
            return {pick_smallest(npu_ptrs)->tag, "background-npu"};
        }
        return {pick_smallest(all_ptrs)->tag, "background-smallest"};
    }

    if (warm_default) {
        return {warm_default->tag, "warm-default"};
    }
    if (!warm_npu_ptrs.empty() || !warm_gpu_ptrs.empty()) {
        // Keep an eligible warm resident instead of reloading; prefer NPU on deterministic tie.
        const Candidate* kept = !warm_npu_ptrs.empty() ? pick_smallest(warm_npu_ptrs) : pick_smallest(warm_gpu_ptrs);
        return {kept->tag, "warm-resident"};
    }
    if (!npu_ptrs.empty()) {
        return {pick_smallest(npu_ptrs)->tag, "default-npu"};
    }
    (void)signals;
    return {pick_smallest(all_ptrs)->tag, "default-smallest"};
}

// In a mixed Core + reviewed (flm/oga-hipep) pool, first reduce the reviewed subset by
// capability-tier ranking so a warm weaker-tier reviewed model never beats a stronger-tier
// reviewed peer on non-Fast requests, then compare that winner against unreviewed Core
// candidates with legacy size/warm ordering so Core packages are never demoted behind tiers.
std::pair<std::string, std::string> choose_legacy_or_mixed(
    const RequestSignals& signals,
    const std::optional<DecisionAnswer>& decision,
    bool is_hard,
    bool is_background,
    const std::vector<Candidate>& eligible,
    const DeviceState& device_state) {
    std::vector<Candidate> unscoped;
    std::vector<Candidate> scoped;
    for (const auto& c : eligible) {
        if (is_capability_ranked_backend(c.backend)) scoped.push_back(c);
        else unscoped.push_back(c);
    }
    if (!unscoped.empty() && scoped.size() > 1) {
        const RequestClass req_class = classify_request(signals, decision);
        const Candidate* best_scoped =
            choose_capability_winner(req_class, scoped, device_state, signals.has_history);
        std::vector<Candidate> reduced = std::move(unscoped);
        if (best_scoped) reduced.push_back(*best_scoped);
        return choose_from_eligible(signals, is_hard, is_background, reduced, device_state);
    }
    return choose_from_eligible(signals, is_hard, is_background, eligible, device_state);
}

}  // namespace

bool decision_can_change_winner(const RequestSignals& signals, const std::vector<Candidate>& eligible,
                                const DeviceState& device_state, const RouteSettings& settings) {
    (void)settings;
    if (eligible.size() <= 1) return false;
    if (!pool_uses_capability_policy(eligible)) {
        const DecisionAnswer d_ef{Difficulty::Easy, 1.0, false, 1.0};
        const DecisionAnswer d_et{Difficulty::Easy, 1.0, true, 1.0};
        const DecisionAnswer d_mt{Difficulty::Medium, 1.0, true, 1.0};
        const DecisionAnswer d_hf{Difficulty::Hard, 1.0, false, 1.0};
        const DecisionAnswer d_ht{Difficulty::Hard, 1.0, true, 1.0};
        const std::string first = choose_legacy_or_mixed(signals, d_ef, false, false, eligible, device_state).first;
        if (choose_legacy_or_mixed(signals, d_et, false, true, eligible, device_state).first != first) return true;
        if (choose_legacy_or_mixed(signals, d_mt, false, true, eligible, device_state).first != first) return true;
        if (choose_legacy_or_mixed(signals, d_hf, true, false, eligible, device_state).first != first) return true;
        if (choose_legacy_or_mixed(signals, d_ht, true, true, eligible, device_state).first != first) return true;
        return false;
    }

    const RequestClass base_cls = classify_request(signals, std::nullopt);
    const RequestClass fast_cls = classify_request(signals, DecisionAnswer{Difficulty::Easy, 1.0, true, 1.0});
    if (fast_cls == base_cls) return false;
    const Candidate* base_w = choose_capability_winner(base_cls, eligible, device_state, signals.has_history);
    const Candidate* fast_w = choose_capability_winner(fast_cls, eligible, device_state, signals.has_history);
    return base_w && fast_w && base_w->tag != fast_w->tag;
}

RouteResult select_route_from_eligible(const RequestSignals& signals,
                                       const std::optional<DecisionAnswer>& decision,
                                       const std::vector<Candidate>& eligible,
                                       std::vector<CandidateEvaluation> evaluations,
                                       const DeviceState& device_state,
                                       const RouteSettings& settings,
                                       std::string_view decision_fallback_reason,
                                       std::vector<std::string> warnings) {
    RouteResult res;
    res.evaluations = std::move(evaluations);
    res.warnings = std::move(warnings);
    if (eligible.empty()) {
        res.ok = false;
        res.error_status = 404;
        res.error_message = "No installed eligible chat model can serve this 'auto' request.";
        return res;
    }

    auto append_thinking_budget_warning = [&](const std::string& chosen_tag) {
        if (!signals.needs_manual_thinking_budget) return;
        for (const auto& c : eligible) {
            if (c.tag == chosen_tag) {
                if (!c.supports_manual_thinking_budget) {
                    res.thinking_budget_degraded = true;
                    if (c.thinking) {
                        res.warnings.push_back(
                            "thinking_budget_ignored: model '" + chosen_tag +
                            "' does not support manual thinking.budget_tokens; using standard reasoning");
                    } else {
                        res.warnings.push_back(
                            "thinking_budget_ignored: model '" + chosen_tag +
                            "' does not support thinking; ignoring thinking.budget_tokens");
                    }
                }
                break;
            }
        }
    };

    if (!pool_uses_capability_policy(eligible)) {
        if (eligible.size() == 1) {
            res.ok = true;
            res.model = eligible[0].tag;
            res.rule = "single-candidate";
            res.reasons.push_back("single_eligible_candidate");
            append_thinking_budget_warning(res.model);
            return res;
        }

        bool is_hard = false;
        bool is_background = false;
        if (decision.has_value()) {
            is_hard = decision->difficulty == Difficulty::Hard;
            is_background = decision->background;
            res.reasons.push_back(std::string("d3_difficulty:") + difficulty_to_string(decision->difficulty));
            res.reasons.push_back(decision->background ? "d3_background:true" : "d3_background:false");
        } else {
            if (!decision_fallback_reason.empty()) {
                res.reasons.push_back("d3_skipped:" + std::string(decision_fallback_reason));
            }
            is_hard = signals.has_tools || (signals.estimated_prompt_tokens > settings.rules_only_hard_prompt_tokens);
            is_background = !signals.stream;
            if (signals.has_tools) res.reasons.push_back("rule_hard:tools");
            if (signals.estimated_prompt_tokens > settings.rules_only_hard_prompt_tokens) {
                res.reasons.push_back("rule_hard:long_prompt");
            }
            if (is_background) res.reasons.push_back("rule_background:non_streamed");
        }

        auto [chosen, sub_rule] = choose_legacy_or_mixed(signals, decision, is_hard, is_background, eligible, device_state);
        res.ok = true;
        res.model = std::move(chosen);
        res.reasons.push_back("selected_by:" + sub_rule);
        res.rule = decision.has_value() ? std::move(sub_rule) : std::string("rules-only");
        append_thinking_budget_warning(res.model);
        return res;
    }

    const RequestClass req_class = classify_request(signals, decision);
    const Candidate* chosen = choose_capability_winner(req_class, eligible, device_state, signals.has_history);
    const CapabilityTier chosen_tier = capability_tier_for(chosen->tag, chosen->backend);
    const bool below_agent_target =
        req_class == RequestClass::Agent &&
        chosen_tier != CapabilityTier::Tier0 &&
        chosen_tier != CapabilityTier::Tier1;

    res.ok = true;
    res.model = chosen->tag;
    res.reasons.push_back(std::string("class:") + request_class_to_string(req_class));
    res.reasons.push_back(std::string("selected_tier:") + capability_tier_to_string(chosen_tier));
    if (eligible.size() == 1) {
        res.reasons.push_back("single_eligible_candidate");
    }
    if (decision.has_value()) {
        res.reasons.push_back(std::string("d3_difficulty:") + difficulty_to_string(decision->difficulty));
        res.reasons.push_back(decision->background ? "d3_background:true" : "d3_background:false");
    } else if (!decision_fallback_reason.empty()) {
        res.reasons.push_back("d3_skipped:" + std::string(decision_fallback_reason));
    }
    if (signals.has_forced_tool_choice) {
        res.reasons.push_back("agent_signal:forced_tool_choice");
    }
    if (signals.has_tool_history) {
        res.reasons.push_back("agent_signal:tool_history");
    }
    if (below_agent_target) {
        res.reasons.push_back("fallback:agent_below_target");
    }

    const std::string sub_rule = below_agent_target
        ? std::string("agent-below-target")
        : (eligible.size() == 1
            ? std::string("single-candidate")
            : (std::string("capability-") + request_class_to_string(req_class)));
    res.reasons.push_back("selected_by:" + sub_rule);
    res.rule = (below_agent_target || eligible.size() == 1 || decision.has_value())
        ? sub_rule : std::string("rules-only");
    append_thinking_budget_warning(res.model);
    return res;
}

RouteResult select_route(const RequestSignals& signals, const std::optional<DecisionAnswer>& decision,
                         const std::vector<Candidate>& all_candidates, const DeviceState& device_state,
                         const RouteSettings& settings, std::string_view decision_fallback_reason,
                         const std::vector<std::string>& excluded_installed_tags) {
    RouteResult res;
    std::vector<Candidate> eligible;
    std::vector<std::string> warnings;
    if (!filter_candidates(signals, all_candidates, eligible, res.evaluations, res.error_message,
                           /*exclude_auto_ineligible=*/true, &res.error_status, &warnings,
                           excluded_installed_tags)) {
        res.ok = false;
        return res;
    }
    return select_route_from_eligible(signals, decision, eligible, std::move(res.evaluations),
                                      device_state, settings, decision_fallback_reason,
                                      std::move(warnings));
}

}  // namespace flm::route
