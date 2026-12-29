/// \file test_auto_route.cpp
/// \brief Pure unit tests for WP-41 automatic model routing: parameter size parsing,
///        --auto-models list parsing, signal extraction, d3 state/reply handling,
///        Q2 capability aggregation, and the complete routing rule table.
///        No engine, HTTP, Boost, or file I/O.
#include "route/auto_route.hpp"
#include "AutoModel/context_length.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace flm::route;
using ojson = nlohmann::ordered_json;

namespace {

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

bool is_valid_utf8(const std::string& s) {
    size_t idx = 0;
    while (idx < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[idx]);
        const size_t len = (c < 0x80) ? 1
            : ((c & 0xE0) == 0xC0) ? 2
            : ((c & 0xF0) == 0xE0) ? 3
            : ((c & 0xF8) == 0xF0) ? 4 : 0;
        if (len == 0 || idx + len > s.size()) return false;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[idx + k]) & 0xC0) != 0x80) return false;
        }
        idx += len;
    }
    return true;
}

Candidate make_candidate(std::string tag, std::string device, std::string size_raw,
                         bool vision = false, bool audio = false, bool tools = true,
                         bool thinking = true, long long ctx = 16384,
                         bool installed = true, bool warm = false, bool is_default = false,
                         bool completion = true) {
    Candidate c;
    c.tag = std::move(tag);
    c.device = std::move(device);
    c.backend = c.device == "gpu" ? "oga-hipep" : "flm";
    c.provider = "builtin";
    c.parameter_size_raw = size_raw;
    c.parameter_size_b = parse_parameter_size(size_raw);
    c.completion = completion;
    c.tools = tools;
    c.vision = vision;
    c.audio = audio;
    c.thinking = thinking;
    c.context_length = ctx;
    c.installed = installed;
    c.warm = warm;
    c.is_default = is_default;
    return c;
}

void test_parameter_size_parsing() {
    std::printf("parameter size parsing\n");
    auto near = [](std::optional<double> v, double expected) {
        return v.has_value() && std::fabs(*v - expected) < 1e-6;
    };
    CHECK(near(parse_parameter_size("0.6B"), 0.6));
    CHECK(near(parse_parameter_size("0.8B"), 0.8));
    CHECK(near(parse_parameter_size("4B"), 4.0));
    CHECK(near(parse_parameter_size("9b"), 9.0));
    CHECK(near(parse_parameter_size("30B-A3B"), 30.0));
    CHECK(near(parse_parameter_size("26B-A3B+0.4B"), 26.0));
    CHECK(near(parse_parameter_size("8B+0.36B"), 8.0));
    CHECK(near(parse_parameter_size("122B-A10B"), 122.0));
    CHECK(near(parse_parameter_size("300M"), 0.3));
    CHECK(near(parse_parameter_size("1.5T"), 1500.0));
    CHECK(near(parse_parameter_size("  14B "), 14.0));
    CHECK(!parse_parameter_size("local").has_value());
    CHECK(!parse_parameter_size("").has_value());
    CHECK(!parse_parameter_size("unknown").has_value());
    CHECK(!parse_parameter_size("0B").has_value());
    CHECK(!parse_parameter_size("-4B").has_value());
    CHECK(!parse_parameter_size("4").has_value());
}

void test_auto_models_list_parsing() {
    std::printf("auto-models list parsing\n");
    std::vector<std::string> out;
    std::string err;

    CHECK(parse_auto_models_list("qwen3.5:4b", out, err));
    CHECK(out == std::vector<std::string>({"qwen3.5:4b"}));

    CHECK(parse_auto_models_list(" qwen3.5:4b , qwen3.5-oga-hipep:9b ", out, err));
    CHECK(out == std::vector<std::string>({"qwen3.5:4b", "qwen3.5-oga-hipep:9b"}));

    for (const char* bad : {"", "   ", ",qwen3.5:4b", "qwen3.5:4b,", "a,,b", "a, ,b", "auto", "qwen3.5:4b,auto", " AUTO "}) {
        CHECK(!parse_auto_models_list(bad, out, err));
        CHECK(!err.empty());
    }
}

void test_signal_extraction() {
    std::printf("signal extraction\n");
    // Base64 image must NOT inflate estimated_prompt_tokens as prose.
    const std::string big_b64(40000, 'A');
    const ojson req_img = {
        {"model", "auto"},
        {"stream", true},
        {"messages", {
            {{"role", "developer"}, {"content", "Be concise."}},
            {{"role", "user"}, {"content", {
                {{"type", "text"}, {"text", "What is in this picture?"}},
                {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + big_b64}}}}
            }}}
        }},
        {"tools", {{{"type", "function"}, {"function", {{"name", "lookup"}, {"parameters", {{"type", "object"}}}}}}}},
        {"tool_choice", "auto"}
    };
    const auto sig = extract_request_signals(req_img, /*tools_effective=*/true);
    CHECK(sig.has_image);
    CHECK(!sig.has_audio);
    CHECK(sig.has_tools);
    CHECK(sig.stream);
    CHECK(sig.has_system);
    CHECK(sig.estimated_prompt_tokens > 0 && sig.estimated_prompt_tokens < 1000);

    // tool_choice: none disables effective tools.
    const auto sig_no_tools = extract_request_signals(req_img, /*tools_effective=*/false);
    CHECK(!sig_no_tools.has_tools);

    // Audio part and legacy images/audios arrays.
    const ojson req_audio = {
        {"messages", {
            {{"role", "user"}, {"content", {
                {{"type", "text"}, {"text", "Transcribe"}},
                {{"type", "input_audio"}, {"input_audio", {{"data", std::string(20000, 'B')}, {"format", "wav"}}}}
            }}}
        }}
    };
    const auto sig_audio = extract_request_signals(req_audio, false);
    CHECK(!sig_audio.has_image);
    CHECK(sig_audio.has_audio);
    CHECK(!sig_audio.has_system);
    CHECK(!sig_audio.stream);
    CHECK(sig_audio.estimated_prompt_tokens < 500);
}

void test_d3_state_builder_and_reply_parser() {
    std::printf("d3 state builder and reply parser\n");
    const ojson messages = {
        {{"role", "system"}, {"content", "System instruction."}},
        {{"role", "user"}, {"content", "SECRET_EARLIER_TURN_MARKER"}},
        {{"role", "assistant"}, {"content", "SECRET_ASSISTANT_MARKER"}},
        {{"role", "user"}, {"content", {
            {{"type", "text"}, {"text", "Latest user question."}},
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,SECRET_IMAGE_PAYLOAD"}}}}
        }}}
    };
    const std::string state = build_d3_state(messages, 512);
    CHECK(state == "System: System instruction.\nUser: Latest user question.");
    CHECK(state.find("SECRET_EARLIER_TURN_MARKER") == std::string::npos);
    CHECK(state.find("SECRET_ASSISTANT_MARKER") == std::string::npos);
    CHECK(state.find("SECRET_IMAGE_PAYLOAD") == std::string::npos);
    CHECK(build_d3_state(ojson::array({{{"role", "user"}, {"content", "Short prompt."}}}), 512) == "User: Short prompt.");

    // UTF-8 safe truncation: multi-byte CJK characters must never be cut mid-codepoint.
    std::string cjk;
    for (int i = 0; i < 600; ++i) cjk += "\xE4\xB8\xAD"; // "中" (3 bytes each)
    const ojson long_msgs = {{{"role", "user"}, {"content", cjk}}};
    const std::string trunc = build_d3_state(long_msgs, 64);
    CHECK(!trunc.empty() && trunc.size() <= static_cast<size_t>(64 * 4) && trunc.size() < cjk.size());
    CHECK(is_valid_utf8(trunc));

    // F1: Long system/developer prompt must never crowd out the last user turn (ASCII and multibyte).
    const size_t default_budget = static_cast<size_t>((512 - 160) * 4);
    {
        const std::string long_sys(2500, 'S');
        const std::string short_usr = "Prove there are infinitely many primes.";
        const ojson msgs = {
            {{"role", "system"}, {"content", long_sys}},
            {{"role", "developer"}, {"content", "Extra developer policy."}},
            {{"role", "user"}, {"content", short_usr}},
        };
        const std::string s = build_d3_state(msgs, 512);
        CHECK(s.size() <= default_budget);
        CHECK(is_valid_utf8(s));
        CHECK(s.rfind("System: ", 0) == 0);
        CHECK(s.find("\nUser: " + short_usr) != std::string::npos);
    }
    {
        std::string long_cjk_sys;
        for (int i = 0; i < 700; ++i) long_cjk_sys += "\xE7\xB3\xBB"; // "系" (3 bytes each, 2100 bytes)
        const std::string short_cjk_usr = "\xE8\xAF\xB7\xE8\xAF\x81\xE6\x98\x8E\xE7\xB4\xA0\xE6\x95\xB0\xE6\x9C\x89\xE6\x97\xA0\xE7\xA9\xB7\xE5\xA4\x9A\xE4\xB8\xAA\xE3\x80\x82";
        const ojson msgs = {
            {{"role", "system"}, {"content", long_cjk_sys}},
            {{"role", "user"}, {"content", short_cjk_usr}},
        };
        const std::string s = build_d3_state(msgs, 512);
        CHECK(s.size() <= default_budget);
        CHECK(is_valid_utf8(s));
        CHECK(s.rfind("System: ", 0) == 0);
        CHECK(s.find("\nUser: " + short_cjk_usr) != std::string::npos);
    }

    // F1: When both system and last user exceed budget, keep overall budget + UTF-8 and prioritize last user text.
    {
        const std::string long_sys(2000, 'S');
        const std::string long_usr(2000, 'U');
        const ojson msgs = {
            {{"role", "system"}, {"content", long_sys}},
            {{"role", "user"}, {"content", long_usr}},
        };
        const std::string s = build_d3_state(msgs, 512);
        CHECK(s.size() <= default_budget);
        CHECK(is_valid_utf8(s));
        const size_t u_pos = s.find("\nUser: ");
        CHECK(u_pos != std::string::npos);
        const size_t sys_len = u_pos > 8 ? (u_pos - 8) : 0;
        const size_t usr_len = (u_pos != std::string::npos) ? (s.size() - (u_pos + 7)) : 0;
        CHECK(usr_len > sys_len && usr_len >= default_budget / 2);
    }
    {
        const ojson msgs = {
            {{"role", "system"}, {"content", cjk}},
            {{"role", "user"}, {"content", cjk}},
        };
        const std::string s = build_d3_state(msgs, 64);
        CHECK(s.size() <= static_cast<size_t>(64 * 4));
        CHECK(is_valid_utf8(s));
        const size_t u_pos = s.find("\nUser: ");
        CHECK(u_pos != std::string::npos);
        const size_t sys_len = u_pos > 8 ? (u_pos - 8) : 0;
        const size_t usr_len = (u_pos != std::string::npos) ? (s.size() - (u_pos + 7)) : 0;
        CHECK(usr_len > sys_len && usr_len >= 128);
    }

    // F1: A textless last user turn must not leak earlier assistant/tool text or substitute a prior user turn.
    {
        const ojson textless_last_user = {
            {{"role", "system"}, {"content", "System policy."}},
            {{"role", "user"}, {"content", "SECRET_PRIOR_USER_TURN"}},
            {{"role", "assistant"}, {"content", "SECRET_ASSISTANT_REPLY"}},
            {{"role", "tool"}, {"content", "SECRET_TOOL_OUTPUT"}},
            {{"role", "user"}, {"content", {
                {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,SECRET_IMG"}}}}
            }}}
        };
        const std::string s = build_d3_state(textless_last_user, 512);
        CHECK(s == "System: System policy.");
        CHECK(s.find("SECRET_PRIOR_USER_TURN") == std::string::npos);
        CHECK(s.find("SECRET_ASSISTANT_REPLY") == std::string::npos);
        CHECK(s.find("SECRET_TOOL_OUTPUT") == std::string::npos);
        CHECK(s.find("SECRET_IMG") == std::string::npos);
        CHECK(s.find("User:") == std::string::npos);

        const ojson no_sys_textless = {
            {{"role", "user"}, {"content", "SECRET_PRIOR_USER_TURN"}},
            {{"role", "assistant"}, {"content", "SECRET_ASSISTANT_REPLY"}},
            {{"role", "tool"}, {"content", "SECRET_TOOL_OUTPUT"}},
            {{"role", "user"}, {"content", ""}}
        };
        CHECK(build_d3_state(no_sys_textless, 512).empty());

        const ojson no_user_at_all = {
            {{"role", "assistant"}, {"content", "SECRET_ASSISTANT_REPLY"}},
            {{"role", "tool"}, {"content", "SECRET_TOOL_OUTPUT"}}
        };
        CHECK(build_d3_state(no_user_at_all, 512).empty());

        const ojson null_last_user = {
            {{"role", "developer"}, {"content", "Developer rule."}},
            {{"role", "user"}, {"content", "SECRET_PRIOR_USER_TURN"}},
            {{"role", "user"}, {"content", nullptr}}
        };
        CHECK(build_d3_state(null_last_user, 512) == "System: Developer rule.");
    }

    // Build two-question request JSON and confirm ONLY difficulty and background exist.
    const ojson d3_req = build_d3_request(state);
    CHECK(d3_req.at("state") == state);
    CHECK(d3_req.at("questions").size() == 2);
    CHECK(d3_req.at("questions").contains("difficulty"));
    CHECK(d3_req.at("questions").contains("background"));
    CHECK(!d3_req.at("questions").contains("waiting"));
    CHECK(!d3_req.at("questions").contains("model"));

    // Reply parsing: threshold boundary 0.49 vs 0.50.
    DecisionAnswer ans;
    std::string reason;
    const ojson ok_49 = {{"answers", {
        {"difficulty", {{"choice", "hard"}, {"confidence", 0.9}}},
        {"background", {{"noul", 0.49}}}
    }}};
    CHECK(parse_d3_decision(200, ok_49, 0.5, ans, reason));
    CHECK(ans.difficulty == Difficulty::Hard && !ans.background);

    const ojson ok_50 = {{"answers", {
        {"difficulty", {{"choice", "easy"}, {"confidence", 0.8}}},
        {"background", {{"noul", 0.50}}}
    }}};
    CHECK(parse_d3_decision(200, ok_50, 0.5, ans, reason));
    CHECK(ans.difficulty == Difficulty::Easy && ans.background);

    // Non-200, per-question error in 200, missing field, bad choice, out-of-range, non-finite.
    CHECK(!parse_d3_decision(422, ok_50, 0.5, ans, reason));
    CHECK(!parse_d3_decision(200, ojson{{"answers", {
        {"difficulty", {{"error", "max_length_exceeded"}}},
        {"background", {{"noul", 0.2}}}
    }}}, 0.5, ans, reason));
    CHECK(!parse_d3_decision(200, ojson{{"answers", {
        {"difficulty", {{"choice", "extreme"}, {"confidence", 0.8}}},
        {"background", {{"noul", 0.2}}}
    }}}, 0.5, ans, reason));
    CHECK(!parse_d3_decision(200, ojson{{"answers", {
        {"difficulty", {{"choice", "medium"}, {"confidence", 0.5}}},
        {"background", {{"noul", 1.5}}}
    }}}, 0.5, ans, reason));
    CHECK(!parse_d3_decision(200, ojson{{"answers", {
        {"difficulty", {{"choice", "medium"}, {"confidence", -0.1}}},
        {"background", {{"noul", 0.2}}}
    }}}, 0.5, ans, reason));
    CHECK(!parse_d3_decision(200, ojson{{"answers", {
        {"difficulty", {{"choice", "medium"}, {"confidence", 0.5}}},
        {"background", {{"noul", std::numeric_limits<double>::quiet_NaN()}}}
    }}}, 0.5, ans, reason));
}

void test_q2_capability_aggregation() {
    std::printf("Q2 capability aggregation\n");
    // Empty pool -> empty capabilities and no context length.
    const auto empty = aggregate_auto_capabilities({});
    CHECK(!empty.completion && !empty.tools && !empty.vision && !empty.audio && !empty.thinking && empty.context_length == 0);

    // Text-only non-thinking + vision/tools/thinking pool.
    const std::vector<Candidate> mixed = {
        make_candidate("llama3.2:1b", "npu", "1B", /*vision=*/false, /*audio=*/false, /*tools=*/false, /*thinking=*/false, 8192),
        make_candidate("qwen3.5:4b", "npu", "4B", /*vision=*/true, /*audio=*/false, /*tools=*/true, /*thinking=*/true, 32768),
    };
    const auto agg_mixed = aggregate_auto_capabilities(mixed);
    CHECK(agg_mixed.completion);
    CHECK(agg_mixed.tools);
    CHECK(agg_mixed.vision);
    CHECK(!agg_mixed.audio);
    CHECK(!agg_mixed.thinking); // intersection: llama3.2 does not think
    CHECK(agg_mixed.context_length == 32768);

    // Both think -> thinking is true.
    const std::vector<Candidate> both_think = {
        make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 16384),
        make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 32768),
    };
    const auto agg_think = aggregate_auto_capabilities(both_think);
    CHECK(agg_think.completion && agg_think.thinking && agg_think.context_length == 32768);
}

void test_routing_truth_table() {
    std::printf("routing truth table\n");
    const RouteSettings settings;
    const RequestSignals simple{.estimated_prompt_tokens = 32};
    const RequestSignals streamed{.stream = true, .estimated_prompt_tokens = 32};

    const auto c4_npu = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 16384, true, true, true);
    const auto c9_gpu = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 32768, true, true, false);
    const auto c4_gpu = make_candidate("gemma3-oga-hipep:4b", "gpu", "4B", true, false, false, false, 16384, true, false, false);
    const auto c1_npu = make_candidate("llama3.2:1b", "npu", "1B", false, false, false, false, 8192, true, false, false);

    // 1. Demanding (d3 hard) -> highest capability tier (Tier 1 9B GPU over Tier 3 4B NPU).
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5:4b";
        const DecisionAnswer hard{Difficulty::Hard, 0.9, false, 0.1};
        const auto r = select_route(simple, hard, {c4_npu, c9_gpu}, dev, settings);
        CHECK(r.ok && r.model == "qwen3.5-oga-hipep:9b" && r.rule == "capability-demanding");

        // Hard + background -> demanding takes priority over fast!
        const DecisionAnswer hard_bg{Difficulty::Hard, 0.8, true, 0.9};
        const auto r2 = select_route(simple, hard_bg, {c4_npu, c9_gpu}, dev, settings);
        CHECK(r2.ok && r2.model == "qwen3.5-oga-hipep:9b" && r2.rule == "capability-demanding");
    }

    // 2. Equal tier (Tier 3) & unranked -> reviewed beats unranked; equal tier breaks ties by
    //    context, idle, warm, canonical tag, independent of insertion order.
    {
        DeviceState dev;
        const auto unk_gpu = make_candidate("local-gpu:local", "gpu", "local");
        const DecisionAnswer hard{Difficulty::Hard, 0.9, false, 0.0};
        // c4_npu is warm (Tier 3, ctx=16384), c4_gpu is cold (Tier 3, ctx=16384), unk_gpu is Unranked.
        const auto r_tie = select_route(simple, hard, {c4_npu, c4_gpu, unk_gpu}, dev, settings);
        CHECK(r_tie.ok && r_tie.model == "qwen3.5:4b" && r_tie.rule == "capability-demanding");
        // Permuted input order gives identical result.
        const auto r_tie2 = select_route(simple, hard, {unk_gpu, c4_gpu, c4_npu}, dev, settings);
        CHECK(r_tie2.ok && r_tie2.model == r_tie.model && r_tie2.rule == r_tie.rule);
        // When both Tier 3 candidates are cold with equal context, lexicographic tag breaks the tie.
        auto c4_npu_cold = c4_npu; c4_npu_cold.warm = false; c4_npu_cold.is_default = false;
        const auto r_cold_tie = select_route(simple, hard, {c4_npu_cold, c4_gpu, unk_gpu}, dev, settings);
        CHECK(r_cold_tie.ok && r_cold_tie.model == "gemma3-oga-hipep:4b");
    }

    // 3. Text-only, tool-free, history-free d3 easy + background -> fast mode (3->2->1->0, skips context tie-break).
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5-oga-hipep:9b";
        const DecisionAnswer bg{Difficulty::Easy, 0.85, true, 0.8};
        // c4_npu (Tier 3, warm, idle) beats c1_npu (Tier 3, cold, idle) and c9_gpu (Tier 1).
        const auto r_idle = select_route(simple, bg, {c4_npu, c9_gpu, c1_npu}, dev, settings);
        CHECK(r_idle.ok && r_idle.model == "qwen3.5:4b" && r_idle.rule == "capability-fast");

        // NPU busy + another Tier 3 candidate on idle GPU (c4_gpu) -> fast stays in Tier 3, preferring idle peer.
        dev.npu_busy = true;
        const auto r_busy_same_tier = select_route(simple, bg, {c4_npu, c4_gpu, c9_gpu}, dev, settings);
        CHECK(r_busy_same_tier.ok && r_busy_same_tier.model == "gemma3-oga-hipep:4b" && r_busy_same_tier.rule == "capability-fast");

        // NPU busy with only Tier 1 GPU peer -> Tier 3 still ranks ahead of Tier 1 in fast mode.
        const auto r_busy_cross_tier = select_route(simple, bg, {c4_npu, c9_gpu, c1_npu}, dev, settings);
        CHECK(r_busy_cross_tier.ok && r_busy_cross_tier.model == "qwen3.5:4b" && r_busy_cross_tier.rule == "capability-fast");
    }

    // 4. Interactive easy (d3 easy, background=false) -> reliable default (0->1->2->3), not downgraded to warm Tier 3.
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5:4b";
        const DecisionAnswer easy{Difficulty::Easy, 0.9, false, 0.1};
        const auto r = select_route(streamed, easy, {c4_npu, c9_gpu, c1_npu}, dev, settings);
        CHECK(r.ok && r.model == "qwen3.5-oga-hipep:9b" && r.rule == "capability-reliable");

        // Tier 1 GPU beats Tier 3 NPU whether warm or cold.
        DeviceState cold;
        auto c4_cold = c4_npu; c4_cold.warm = false; c4_cold.is_default = false;
        auto c9_cold = c9_gpu; c9_cold.warm = false; c9_cold.is_default = false;
        const auto r_cold = select_route(streamed, easy, {c4_cold, c9_cold, c1_npu}, cold, settings);
        CHECK(r_cold.ok && r_cold.model == "qwen3.5-oga-hipep:9b" && r_cold.rule == "capability-reliable");

        // Tier 3-only pool: larger usable context wins for reliable default.
        const auto r_t3_only = select_route(streamed, easy, {c4_cold, c1_npu}, cold, settings);
        CHECK(r_t3_only.ok && r_t3_only.model == "qwen3.5:4b" && r_t3_only.rule == "capability-reliable");
    }

    // 5. Rules-only path (no decision): reliable default (0->1->2->3); weak busy peer cannot preempt stronger tier;
    //    same-tier busy peer bypasses in both directions.
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5:4b";

        RequestSignals with_tools = streamed;
        with_tools.has_tools = true;
        const auto r_tools = select_route(with_tools, std::nullopt, {c4_npu, c9_gpu}, dev, settings, "no_decision_model");
        CHECK(r_tools.ok && r_tools.model == "qwen3.5-oga-hipep:9b" && r_tools.rule == "rules-only");

        RequestSignals long_prompt = streamed;
        long_prompt.estimated_prompt_tokens = 600;
        const auto r_long = select_route(long_prompt, std::nullopt, {c4_npu, c9_gpu}, dev, settings, "no_decision_model");
        CHECK(r_long.ok && r_long.model == "qwen3.5-oga-hipep:9b" && r_long.rule == "rules-only");

        // NPU busy -> Tier 1 GPU is already preferred and idle.
        dev.npu_busy = true;
        const auto r_npu_busy = select_route(streamed, std::nullopt, {c4_npu, c9_gpu}, dev, settings, "npu_busy");
        CHECK(r_npu_busy.ok && r_npu_busy.model == "qwen3.5-oga-hipep:9b" && r_npu_busy.rule == "rules-only");

        // Cross-tier GPU busy -> warm idle Tier 3 NPU MUST NOT preempt Tier 1 GPU.
        DeviceState rev;
        rev.gpu_busy = true;
        rev.warm_npu_tag = "qwen3.5:4b";
        rev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        rev.default_tag = "qwen3.5-oga-hipep:9b";
        auto c4_w = c4_npu; c4_w.is_default = false;
        auto c9_w = c9_gpu; c9_w.is_default = true;
        const auto r_gpu_busy = select_route(streamed, std::nullopt, {c4_w, c9_w}, rev, settings, "gpu_busy");
        CHECK(r_gpu_busy.ok && r_gpu_busy.model == "qwen3.5-oga-hipep:9b" && r_gpu_busy.rule == "rules-only");
        const auto r_gpu_busy_tools = select_route(with_tools, std::nullopt, {c4_w, c9_w}, rev, settings, "gpu_busy");
        CHECK(r_gpu_busy_tools.ok && r_gpu_busy_tools.model == "qwen3.5-oga-hipep:9b" && r_gpu_busy_tools.rule == "rules-only");
        CHECK(!decision_can_change_winner(with_tools, {c4_w, c9_w}, rev, settings));

        // Same-tier equal-context warm peers (Tier 1 NPU + Tier 1 GPU) bypass busy peer in both directions.
        const auto c9_npu = make_candidate("qwen3.5:9b", "npu", "9B", true, false, true, true, 32768, true, true, true);
        DeviceState same_npu_busy;
        same_npu_busy.npu_busy = true;
        same_npu_busy.warm_npu_tag = c9_npu.tag;
        same_npu_busy.warm_gpu_tag = c9_gpu.tag;
        CHECK(select_route(with_tools, std::nullopt, {c9_npu, c9_gpu}, same_npu_busy, settings, "npu_busy").model == c9_gpu.tag);
        DeviceState same_gpu_busy = same_npu_busy;
        same_gpu_busy.npu_busy = false;
        same_gpu_busy.gpu_busy = true;
        CHECK(select_route(with_tools, std::nullopt, {c9_npu, c9_gpu}, same_gpu_busy, settings, "gpu_busy").model == c9_npu.tag);

        // NPU busy + cold Tier 1 GPU -> still picks Tier 1 GPU on reliable default (tier precedes warm).
        DeviceState single;
        single.npu_busy = true;
        single.warm_npu_tag = "qwen3.5:4b";
        single.default_tag = "qwen3.5:4b";
        auto c9_cold = c9_gpu; c9_cold.warm = false; c9_cold.is_default = false;
        const auto r_single = select_route(streamed, std::nullopt, {c4_npu, c9_cold}, single, settings, "npu_busy");
        CHECK(r_single.ok && r_single.model == "qwen3.5-oga-hipep:9b" && r_single.rule == "rules-only");
    }

    // 6. Single eligible candidate and interactive streaming turns skip d3; non-streaming one-shot can reach Fast.
    {
        DeviceState dev;
        CHECK(!decision_can_change_winner(streamed, {c4_npu}, dev, settings));
        CHECK(!decision_can_change_winner(streamed, {c4_npu, c9_gpu}, dev, settings));
        CHECK(decision_can_change_winner(simple, {c4_npu, c9_gpu}, dev, settings));
        const auto r = select_route(streamed, std::nullopt, {c4_npu}, dev, settings, "single_candidate");
        CHECK(r.ok && r.model == "qwen3.5:4b" && r.rule == "single-candidate");
    }

    // 7. Filtering: disjoint features -> empty 404 diagnostic; context fit; uninstalled/non-chat excluded.
    {
        DeviceState dev;
        const auto vision_only = make_candidate("vis:4b", "npu", "4B", /*vision=*/true, false, /*tools=*/false);
        const auto tools_only = make_candidate("tls:4b", "npu", "4B", /*vision=*/false, false, /*tools=*/true);
        const auto uninstalled_both = make_candidate("both:9b", "gpu", "9B", true, false, true, true, 16384, /*installed=*/false);
        const auto non_chat = make_candidate("d3:mini", "npu", "4B", true, true, true, true, 32768, true, false, false, /*completion=*/false);

        RequestSignals img_and_tools;
        img_and_tools.has_image = true;
        img_and_tools.has_tools = true;
        img_and_tools.estimated_prompt_tokens = 40;
        const auto r_disjoint = select_route(img_and_tools, std::nullopt, {vision_only, tools_only, uninstalled_both, non_chat}, dev, settings);
        CHECK(!r_disjoint.ok);
        CHECK(r_disjoint.error_message.find("vision") != std::string::npos || r_disjoint.error_message.find("image") != std::string::npos);
        CHECK(r_disjoint.error_message.find("tools") != std::string::npos);
        CHECK(r_disjoint.error_message.find("vis:4b") != std::string::npos);
        CHECK(r_disjoint.error_message.find("tls:4b") != std::string::npos);
        CHECK(r_disjoint.error_message.find("d3:mini") == std::string::npos);

        // Prompt exceeds context length -> excluded.
        RequestSignals huge;
        huge.estimated_prompt_tokens = 20000;
        const auto r_ctx = select_route(huge, std::nullopt, {c4_npu, c9_gpu}, dev, settings);
        CHECK(r_ctx.ok && r_ctx.model == "qwen3.5-oga-hipep:9b" && r_ctx.rule == "single-candidate");

        // Empty candidate list -> diagnostic names "none".
        const auto r_empty = select_route(simple, std::nullopt, {}, dev, settings);
        CHECK(!r_empty.ok && r_empty.error_message.find("none") != std::string::npos);

        // SOL-03: image_raw requires supports_raw_image (MiniCPM-V), rejected on generic vision models.
        const ojson raw_req = {
            {"messages", {{{"role", "user"}, {"content", {
                {{"type", "text"}, {"text", "describe"}},
                {{"type", "image_raw"}, {"image_raw", {{"width", 1}, {"height", 1}, {"data", "AAAA"}}}}
            }}}}}
        };
        const auto raw_sig = extract_request_signals(raw_req, false);
        CHECK(raw_sig.has_image && raw_sig.has_raw_image);
        const auto r_raw_reject = select_route(raw_sig, std::nullopt, {c4_npu, c9_gpu}, dev, settings);
        CHECK(!r_raw_reject.ok && r_raw_reject.error_message.find("raw_rgb8_image") != std::string::npos);
        auto minicpm = make_candidate("minicpm-v-4.7:8b", "npu", "8B", /*vision=*/true, false, false);
        minicpm.supports_raw_image = model_family_supports_raw_image("minicpm-v-4.7");
        const auto r_raw_ok = select_route(raw_sig, std::nullopt, {c4_npu, minicpm}, dev, settings);
        CHECK(r_raw_ok.ok && r_raw_ok.model == "minicpm-v-4.7:8b" && r_raw_ok.rule == "single-candidate");

        auto bf16 = make_candidate("minicpm-v-4.7-bf16:1b", "npu", "1B", /*vision=*/true, false, false);
        bf16.supports_raw_image = model_family_supports_raw_image("minicpm-v-4.7-bf16");
        const auto r_bf16 = select_route(raw_sig, std::nullopt, {c4_npu, bf16}, dev, settings);
        CHECK(r_bf16.ok && r_bf16.model == "minicpm-v-4.7-bf16:1b" && r_bf16.rule == "single-candidate");
        CHECK(!model_family_supports_raw_image("minicpm5"));
        CHECK(!model_family_supports_raw_image("qwen3.5"));
    }
}

void test_r2t2_direct_chat_and_auto_exclusion() {
    std::printf("r2t2 direct chat gate and auto exclusion\n");
    // Direct/default Chat gate allows completion models and R2T2, rejecting d3/Whisper/other non-chat.
    CHECK(allows_direct_chat_model(true, "qwen3.5"));
    CHECK(allows_direct_chat_model(false, "r2t2"));
    CHECK(allows_direct_chat_model(false, "qwen3-asr"));
    CHECK(!allows_direct_chat_model(false, "d3"));
    CHECK(!allows_direct_chat_model(false, "d1"));
    CHECK(!allows_direct_chat_model(false, "whisper-v3"));
    CHECK(!allows_direct_chat_model(false, "whisper"));
    CHECK(!allows_direct_chat_model(false, "embed-gemma"));
    CHECK(!allows_direct_chat_model(false, "other-non-chat"));

    // Installed audio-capable R2T2 (completion=false from capabilities_of) never enters auto or Q2 virtual capabilities.
    const RouteSettings settings;
    const auto r2t2 = make_candidate("r2t2:1.7b", "npu", "2B", false, /*audio=*/true, false, false, 0,
                                     /*installed=*/true, /*warm=*/true, /*is_default=*/true, /*completion=*/false);
    const auto qwen_text = make_candidate("qwen3.5:4b", "npu", "4B", true, /*audio=*/false, true, true, 32768);
    const auto gemma_audio = make_candidate("gemma4e:4b", "npu", "4B", true, /*audio=*/true, true, true, 16384);
    DeviceState dev;
    dev.warm_npu_tag = "r2t2:1.7b";
    dev.default_tag = "r2t2:1.7b";

    const RequestSignals audio_sig{.has_audio = true, .estimated_prompt_tokens = 140};
    const auto no_audio_chat = select_route(audio_sig, std::nullopt, {r2t2, qwen_text}, dev, settings);
    CHECK(!no_audio_chat.ok && no_audio_chat.error_message.find("r2t2:1.7b") == std::string::npos);

    const auto with_audio_chat = select_route(audio_sig, std::nullopt, {r2t2, qwen_text, gemma_audio}, dev, settings);
    CHECK(with_audio_chat.ok && with_audio_chat.model == "gemma4e:4b");

    const auto agg = aggregate_auto_capabilities({r2t2, qwen_text});
    CHECK(agg.completion && !agg.audio);
    const auto agg_only_r2t2 = aggregate_auto_capabilities({r2t2});
    CHECK(!agg_only_r2t2.completion && !agg_only_r2t2.audio && agg_only_r2t2.context_length == 0);
}

void test_single_turn_filtering() {
    std::printf("single-turn filtering\n");
    auto flash = make_candidate("gemma4e-flash:e4b", "npu", "8B", true, false, false, true, 1024);
    flash.single_turn = flm::is_single_turn(ojson{{"label", ojson::array({"vision", "single-turn"})}});
    const auto qwen = make_candidate("qwen3:4b", "npu", "4B", false, false, false, true, 8192);
    const DecisionAnswer hard{Difficulty::Hard, 0.9, false, 0.1};
    const ojson user = {{"role", "user"}, {"content", "Summarize this."}};
    ojson request = {{"messages", ojson::array({user})}};
    const auto single = extract_request_signals(request, false);

    // Conversational Auto excludes single-turn packages even on turn 1, including singleton and aggregate.
    const auto turn1_mixed = select_route(single, hard, {qwen, flash}, {}, {});
    CHECK(turn1_mixed.ok && turn1_mixed.model == qwen.tag && turn1_mixed.rule == "single-candidate");
    CHECK(!select_route(single, hard, {flash}, {}, {}).ok);
    const auto agg_flash = aggregate_auto_capabilities({flash});
    CHECK(!agg_flash.completion && !agg_flash.vision && agg_flash.context_length == 0);

    // Named preview (filter_candidates with exclude_auto_ineligible=false) preserves turn-1 single-turn access.
    {
        std::vector<Candidate> elig;
        std::vector<CandidateEvaluation> evals;
        std::string err;
        CHECK(filter_candidates(single, {flash}, elig, evals, err));
        CHECK(elig.size() == 1 && elig[0].tag == flash.tag);
    }

    for (const auto& flag : {ojson(false), ojson(nullptr)}) {
        request["continue_final_message"] = flag;
        CHECK(!extract_request_signals(request, false).requires_multi_turn);
    }
    request["continue_final_message"] = true;
    CHECK(extract_request_signals(request, false).requires_multi_turn);

    // A tool-calling assistant turn counts even without text content.
    const ojson calls = ojson::array({ojson{{"id", "call_1"}, {"type", "function"},
        {"function", {{"name", "lookup"}, {"arguments", "{}"}}}}});
    const ojson assistant_call = {{"role", "assistant"}, {"content", nullptr}, {"tool_calls", calls}};
    const ojson result = {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "Ready"}};
    const ojson assistant_prefix = {{"role", "assistant"}, {"content", "The summary is"}};
    const ojson history = {{"messages", ojson::array({user, assistant_call, result})}};
    const ojson continuation = {{"messages", ojson::array({user, assistant_prefix})},
                                {"continue_final_message", true}};

    // Tool history -> Agent class -> Tier 3 qwen gets agent-below-target.
    {
        const auto signals = extract_request_signals(history, false);
        CHECK(signals.requires_multi_turn && signals.has_tool_history);
        const auto routed = select_route(signals, hard, {qwen, flash}, {}, {});
        CHECK(routed.ok && routed.model == qwen.tag && routed.rule == "agent-below-target");
    }
    // Plain assistant continuation -> NOT tool history -> single-candidate.
    {
        const auto signals = extract_request_signals(continuation, false);
        CHECK(signals.requires_multi_turn && !signals.has_tool_history);
        const auto routed = select_route(signals, hard, {qwen, flash}, {}, {});
        CHECK(routed.ok && routed.model == qwen.tag && routed.rule == "single-candidate");
    }
    // Named preview on multi-turn single-turn still reports missing:multi_turn.
    for (const auto& body : {history, continuation}) {
        const auto signals = extract_request_signals(body, false);
        std::vector<Candidate> elig;
        std::vector<CandidateEvaluation> evals;
        std::string err;
        CHECK(!filter_candidates(signals, {flash}, elig, evals, err));
        CHECK(err.find("multi-turn") != std::string::npos);
        CHECK(evals.size() == 1 && !evals.front().eligible &&
              evals.front().rejected_reason == "missing:multi_turn");
    }
}

void test_wp57_per_candidate_context_fit() {
    std::printf("wp57 per-candidate context fit\n");
    const RouteSettings settings;
    DeviceState dev;
    dev.warm_npu_tag = "qwen3.5:4b";
    dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
    dev.default_tag = "qwen3.5:4b";

    // 1. Requested output-budget parsing (matches output_budget precedence), NPU capping vs strict OGA/core enforcement.
    {
        auto c4 = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, true, true);
        auto c9 = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, true, false);
        ojson req = {
            {"messages", ojson::array({ojson{{"role", "user"}, {"content", std::string(8040, 'a')}}})},
            {"max_tokens", 64},
        };
        const auto sig = extract_request_signals(req, false);
        CHECK(sig.requested_output_tokens == 64);
        CHECK(sig.estimated_prompt_tokens <= 2048);
        // Cross-backend clamp parity: when the prompt fits (offered > 0) and requested max_tokens exceeds
        // available output, all backends stay eligible and clamp instead of failing with HTTP 400.
        // Only offered == 0 (prompt leaves no output room) fails with HTTP 400.
        CHECK(select_route(sig, std::nullopt, {c4}, dev, settings).ok);
        c4.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, offered_output_tokens({2014, 4, 4, 2048, 2048, false}), ""};
        const auto r_npu_clamped = select_route(sig, std::nullopt, {c4}, dev, settings);
        CHECK(r_npu_clamped.ok && r_npu_clamped.evaluations[0].max_output_tokens == 34);
        // NPU still rejects when prompt leaves 0 output tokens (offered == 0).
        c4.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2048, offered_output_tokens({2048, 4, 4, 2048, 2048, false}), ""};
        CHECK(!select_route(sig, std::nullopt, {c4}, dev, settings).ok);
        // OGA ("oga-hipep") also clamps when prompt fits and rejects when offered == 0.
        CHECK(select_route(sig, std::nullopt, {c9}, dev, settings).ok);
        c9.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, offered_output_tokens({2014, 4, 4, 2048, 2047, true}), ""};
        CHECK(select_route(sig, std::nullopt, {c9}, dev, settings).ok);
        c9.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2047, offered_output_tokens({2047, 4, 4, 2048, 2047, true}), ""};
        CHECK(!select_route(sig, std::nullopt, {c9}, dev, settings).ok);
        // corelib ("core") and custom extension backends follow the same clamp rule.
        auto c_core = make_candidate("qwen4-core:35b-a3b", "npu", "35B", false, false, true, true, 2048, true, true, false);
        c_core.backend = "core";
        c_core.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, 33, ""};
        CHECK(select_route(sig, std::nullopt, {c_core}, dev, settings).ok);
        auto c_ext = make_candidate("ext:4b", "npu", "4B", false, false, true, true, 2048, true, true, false);
        c_ext.backend = "custom-ext";
        c_ext.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, 33, ""};
        CHECK(select_route(sig, std::nullopt, {c_ext}, dev, settings).ok);
        // Pure resolve_output_budget helper contract.
        const auto ob_none = resolve_output_budget(0, 0, 64);
        CHECK(ob_none.effective_limit == 0 && !ob_none.capped);
        const auto ob_clamp_avail = resolve_output_budget(996, 0, 1536);
        CHECK(ob_clamp_avail.effective_limit == 996 && ob_clamp_avail.capped);
        const auto ob_clamp_backend = resolve_output_budget(996, 512, 1536);
        CHECK(ob_clamp_backend.effective_limit == 512 && ob_clamp_backend.capped);
        const auto ob_fits = resolve_output_budget(996, 0, 256);
        CHECK(ob_fits.effective_limit == 256 && !ob_fits.capped);
        const auto ob_default = resolve_output_budget(996, 512, std::nullopt);
        CHECK(ob_default.effective_limit == 512 && !ob_default.capped);
        const auto ob_max_ll = resolve_output_budget(7691, 0, std::numeric_limits<long long>::max());
        CHECK(ob_max_ll.effective_limit == 7691 && ob_max_ll.capped);
        // Same request with max_completion_tokens when max_tokens absent, and max_tokens=0 does not fall through.
        ojson req_comp = {
            {"messages", ojson::array({ojson{{"role", "user"}, {"content", "hi"}}})},
            {"max_completion_tokens", 64},
        };
        CHECK(extract_request_signals(req_comp, false).requested_output_tokens == 64);
        ojson req_zero = {
            {"messages", ojson::array({ojson{{"role", "user"}, {"content", "hi"}}})},
            {"max_tokens", 0},
            {"max_completion_tokens", 64},
        };
        CHECK(!extract_request_signals(req_zero, false).requested_output_tokens.has_value());
    }

    // 2. Backend boundary arithmetic: one token below, at, and above NPU & OGA limits.
    {
        // NPU Qwen3.5 think=false: trim=4, lead=4, MAX_L=2048, decode_cap=2048 -> offered = 2048 - rendered.
        CHECK(offered_output_tokens({2039, 4, 4, 2048, 2048, false}) == 9);
        CHECK(offered_output_tokens({2040, 4, 4, 2048, 2048, false}) == 8);
        CHECK(offered_output_tokens({2041, 4, 4, 2048, 2048, false}) == 7);
        CHECK(offered_output_tokens({2047, 4, 4, 2048, 2048, false}) == 1);
        CHECK(offered_output_tokens({2048, 4, 4, 2048, 2048, false}) == 0);
        // NPU Qwen3.5 think=true: trim=2, lead=4 -> prefill=rendered-2, effective=rendered+2.
        CHECK(offered_output_tokens({2045, 2, 4, 2048, 2048, false}) == 1);
        CHECK(offered_output_tokens({2046, 2, 4, 2048, 2048, false}) == 0);
        // OGA Qwen3.5 9B think=false: decode_cap=2047, cap_uses_rendered_tokens=true -> offered = 2047 - rendered.
        CHECK(offered_output_tokens({2038, 4, 4, 2048, 2047, true}) == 9);
        CHECK(offered_output_tokens({2039, 4, 4, 2048, 2047, true}) == 8);
        CHECK(offered_output_tokens({2040, 4, 4, 2048, 2047, true}) == 7);
        CHECK(offered_output_tokens({2046, 4, 4, 2048, 2047, true}) == 1);
        CHECK(offered_output_tokens({2047, 4, 4, 2048, 2047, true}) == 0);
        // OGA Qwen3.5 9B think=true: prefill+lead guard catches rendered=2046 (prefill=2044, 2044+4>=2048 -> 0).
        CHECK(offered_output_tokens({2045, 2, 4, 2048, 2047, true}) == 2);
        CHECK(offered_output_tokens({2046, 2, 4, 2048, 2047, true}) == 0);
        // SOL-02: NPU continue_final / qwen4 (_shared_generate, first_token_from_prefill=true):
        // rendered=2047, MAX_L=2048 offers 2 tokens (prefill sample + 1 decode forward); rendered=2048 offers 0.
        CHECK(offered_output_tokens({2047, 0, 0, 2048, 2048, false, true}) == 2);
        CHECK(offered_output_tokens({2048, 0, 0, 2048, 2048, false, true}) == 0);
    }

    // Helper for 4-ID and 640-ID tool-history fixtures matching wire format (arguments as JSON string).
    auto make_tool_history_req = [](int count, int max_tokens) {
        std::string ids = "{\"ids\":[";
        for (int i = 0; i < count; ++i) {
            if (i) ids.push_back(',');
            ids += std::to_string(i);
        }
        ids += "]}";
        ojson tool = {{"type", "function"}, {"function", {{"name", "archive"}, {"description", "Store IDs."}}}};
        ojson msgs = ojson::array({
            ojson{{"role", "user"}, {"content", "Store the following sample IDs."}},
            ojson{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", ojson::array({
                ojson{{"id", "call_1"}, {"type", "function"}, {"function", {{"name", "archive"}, {"arguments", ids}}}}
            })}},
            ojson{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "Stored."}},
            ojson{{"role", "user"}, {"content", "Acknowledge with just OK."}},
        });
        ojson req = {{"messages", msgs}, {"tools", ojson::array({tool})}};
        if (max_tokens > 0) req["max_tokens"] = max_tokens;
        return req;
    };

    // 3. 4-ID fixture: both fit exact; 640-ID fixture: heuristic ~711 would pass, exact 3415/3423 rejects both.
    {
        auto c4 = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, true, true);
        auto c9 = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, true, false);

        const auto sig4 = extract_request_signals(make_tool_history_req(4, 8), true);
        c4.context_fit = CandidateContextFit{ContextCheckSource::Exact, 337, offered_output_tokens({337, 4, 4, 2048, 2048, false}), ""};
        c9.context_fit = CandidateContextFit{ContextCheckSource::Exact, 345, offered_output_tokens({345, 4, 4, 2048, 2047, true}), ""};
        const auto r4 = select_route(sig4, std::nullopt, {c4, c9}, dev, settings);
        CHECK(r4.ok && r4.evaluations.size() == 2 && r4.evaluations[0].eligible && r4.evaluations[1].eligible);
        CHECK(r4.evaluations[0].context_source == ContextCheckSource::Exact && r4.evaluations[0].prompt_tokens == 337);
        CHECK(r4.evaluations[1].context_source == ContextCheckSource::Exact && r4.evaluations[1].prompt_tokens == 345);

        const auto sig640 = extract_request_signals(make_tool_history_req(640, 8), true);
        // Heuristic alone is well below 2048 (~711 tokens), proving exact per-candidate counts drive exclusion.
        CHECK(sig640.estimated_prompt_tokens < 2048);
        c4.context_fit = CandidateContextFit{ContextCheckSource::Exact, 3415, offered_output_tokens({3415, 4, 4, 2048, 2048, false}), ""};
        c9.context_fit = CandidateContextFit{ContextCheckSource::Exact, 3423, offered_output_tokens({3423, 4, 4, 2048, 2047, true}), ""};
        const auto r640 = select_route(sig640, std::nullopt, {c4, c9}, dev, settings);
        CHECK(!r640.ok);
        CHECK(r640.error_message.find("estimated tokens") == std::string::npos);
        CHECK(r640.evaluations.size() == 2 && !r640.evaluations[0].eligible && !r640.evaluations[1].eligible);
    }

    // 4. Two equal-cap candidates with different rendered lengths: mixed-fit (only NPU fits) survives peer failure,
    //    even under hard difficulty or busy NPU (must NEVER admit an over-window GPU!).
    {
        auto c4 = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, true, true);
        auto c9 = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, true, false);
        c4.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2036, offered_output_tokens({2036, 4, 4, 2048, 2048, false}), ""};
        c9.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2044, offered_output_tokens({2044, 4, 4, 2048, 2047, true}), ""};

        // Without max_tokens (needs >= 1): NPU offers 12, GPU offers 3 -> BOTH fit.
        RequestSignals no_budget;
        no_budget.estimated_prompt_tokens = 300;  // keep complexity estimate independent of exact counts
        const auto both_fit = select_route(no_budget, DecisionAnswer{Difficulty::Hard, 0.9, false, 0.1}, {c4, c9}, dev, settings);
        CHECK(both_fit.ok && both_fit.model == "qwen3.5-oga-hipep:9b");

        // With max_tokens=8: NPU offers 12 >= 8 (full fit), GPU offers 3 < 8 (capped) -> Tier-1C picks NPU.
        RequestSignals with_budget = no_budget;
        with_budget.requested_output_tokens = 8;
        DeviceState busy_npu = dev;
        busy_npu.npu_busy = true;
        const auto npu_only = select_route(with_budget, DecisionAnswer{Difficulty::Hard, 0.9, false, 0.1}, {c4, c9}, busy_npu, settings);
        CHECK(npu_only.ok && npu_only.model == "qwen3.5:4b" && npu_only.rule == "single-candidate");
        CHECK(npu_only.evaluations.size() == 2 && npu_only.evaluations[0].eligible && !npu_only.evaluations[1].eligible);
        CHECK(npu_only.evaluations[1].rejected_reason == "output_capped");

        // With max_tokens=13: BOTH offer > 0 tokens (12 and 3), so neither is hard-rejected; Auto keeps both eligible and clamps.
        RequestSignals too_much_out = no_budget;
        too_much_out.requested_output_tokens = 13;
        const auto both_clamped = select_route(too_much_out, std::nullopt, {c4, c9}, dev, settings);
        CHECK(both_clamped.ok);
        CHECK(both_clamped.evaluations[0].eligible && both_clamped.evaluations[0].max_output_tokens == 12);
        CHECK(both_clamped.evaluations[1].eligible && both_clamped.evaluations[1].max_output_tokens == 3);
        // When NPU prompt leaves 0 output tokens too (offered=0), GPU still offers 3 (> 0) so GPU serves it;
        // only when BOTH offer 0 tokens does routing fail with 400.
        auto c4_full = c4;
        c4_full.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2048, offered_output_tokens({2048, 4, 4, 2048, 2048, false}), ""};
        const auto gpu_fallback = select_route(too_much_out, std::nullopt, {c4_full, c9}, dev, settings);
        CHECK(gpu_fallback.ok && gpu_fallback.model == "qwen3.5-oga-hipep:9b");
        auto c9_full = c9;
        c9_full.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2047, offered_output_tokens({2047, 4, 4, 2048, 2047, true}), ""};
        CHECK(!select_route(too_much_out, std::nullopt, {c4_full, c9_full}, dev, settings).ok);
        // Exact per-candidate rendered counts stay distinct from signals.estimated_prompt_tokens:
        // both candidates fit ctx=2048, and WP-71 capability ranking picks Tier 1 GPU over Tier 3 NPU
        // without using a 512-token cutoff; legacy non-FLM/non-HiPEP pools still honor rules_only_hard_prompt_tokens.
        auto c4_med = c4;
        auto c9_med = c9;
        c4_med.context_fit = CandidateContextFit{ContextCheckSource::Exact, 900, 1148, ""};
        c9_med.context_fit = CandidateContextFit{ContextCheckSource::Exact, 908, 1139, ""};
        const auto rules_sep = select_route(no_budget, std::nullopt, {c4_med, c9_med}, dev, settings, "no_decision_model");
        CHECK(rules_sep.ok && rules_sep.model == "qwen3.5-oga-hipep:9b" && rules_sep.rule == "rules-only");
        CHECK(rules_sep.evaluations[0].prompt_tokens == 900 && rules_sep.evaluations[1].prompt_tokens == 908);
    }

    // 5. Cold / unsupported / media candidates stay Estimated/Unknown and never copy a warm peer's exact count;
    //    candidate-specific non-context rejections (e.g. image placeholder in text-only turn) never misreport context_length.
    {
        auto warm_npu = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, true, true);
        auto cold_gpu = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, false, false);
        warm_npu.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2500, 0, ""};
        cold_gpu.context_fit = CandidateContextFit{ContextCheckSource::Estimated, 400, std::nullopt, ""};
        RequestSignals sig;
        sig.estimated_prompt_tokens = 400;
        sig.requested_output_tokens = 8;
        const auto r = select_route(sig, std::nullopt, {warm_npu, cold_gpu}, dev, settings);
        CHECK(r.ok && r.model == "qwen3.5-oga-hipep:9b");
        CHECK(r.evaluations[0].context_source == ContextCheckSource::Exact && !r.evaluations[0].eligible);
        CHECK(r.evaluations[1].context_source == ContextCheckSource::Estimated && r.evaluations[1].eligible);
        CHECK(!r.evaluations[1].prompt_tokens.has_value());

        // Unknown exact count on media/error never advertises exact.
        auto media_npu = warm_npu;
        media_npu.context_fit = CandidateContextFit{ContextCheckSource::Unknown, std::nullopt, std::nullopt, ""};
        RequestSignals media_sig;
        media_sig.has_image = true;
        media_sig.estimated_prompt_tokens = 300;
        const auto rm = select_route(media_sig, std::nullopt, {media_npu}, dev, settings);
        CHECK(rm.ok && rm.evaluations[0].context_source == ContextCheckSource::Unknown);
        CHECK(!rm.evaluations[0].prompt_tokens.has_value());

        // Non-context candidate rejection removes only that candidate without blaming context_length.
        auto bad_npu = warm_npu;
        bad_npu.context_fit = CandidateContextFit{ContextCheckSource::Unknown, std::nullopt, std::nullopt, "prompt_incompatible"};
        const auto rp = select_route(sig, std::nullopt, {bad_npu, cold_gpu}, dev, settings);
        CHECK(rp.ok && rp.model == "qwen3.5-oga-hipep:9b");
        CHECK(rp.evaluations[0].rejected_reason == "missing:prompt_incompatible");
        const auto rp_only = select_route(sig, std::nullopt, {bad_npu}, dev, settings);
        CHECK(!rp_only.ok && rp_only.error_message.find("estimated tokens") == std::string::npos);
    }

    // 6. Review fix: symmetric output-budget handling prevents warm/cold reload ping-pong under large max_tokens.
    {
        RequestSignals big_out;
        big_out.estimated_prompt_tokens = 500;
        big_out.requested_output_tokens = 4096;

        // 6a. Warm NPU ("flm", Tier 3, ctx=2048) + Cold GPU ("oga-hipep", Tier 1, ctx=2048):
        //     Neither fits 4096 without clamping, so both remain eligible and WP-71 picks Tier 1 consistently
        //     with 6b (no warm<->cold ping-pong). Hot-context protection still blocks eviction when >=32k.
        auto warm_npu = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, true, true);
        auto cold_gpu = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, false, false);
        warm_npu.context_fit = CandidateContextFit{ContextCheckSource::Exact, 500, 1548, ""};
        cold_gpu.context_fit = CandidateContextFit{ContextCheckSource::Estimated, 500, std::nullopt, ""};
        DeviceState npu_only;
        npu_only.warm_npu_tag = "qwen3.5:4b";
        npu_only.default_tag = "qwen3.5:4b";
        const auto r_clamp_npu = select_route(big_out, std::nullopt, {warm_npu, cold_gpu}, npu_only, settings);
        CHECK(r_clamp_npu.ok && r_clamp_npu.model == "qwen3.5-oga-hipep:9b");
        CHECK(r_clamp_npu.evaluations[0].eligible && r_clamp_npu.evaluations[1].eligible);

        // 6b. Warm GPU ("oga-hipep", ctx=2048) + Cold NPU ("flm", ctx=2048):
        //     Neither fits 4096 without clamping, so both stay eligible and warm GPU is kept (no ping-pong).
        auto cold_npu = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, false, false);
        auto warm_gpu = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, true, true);
        cold_npu.context_fit = CandidateContextFit{ContextCheckSource::Estimated, 500, std::nullopt, ""};
        warm_gpu.context_fit = CandidateContextFit{ContextCheckSource::Exact, 500, 1547, ""};
        DeviceState gpu_only;
        gpu_only.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        gpu_only.default_tag = "qwen3.5-oga-hipep:9b";
        const auto r_turn1 = select_route(big_out, std::nullopt, {cold_npu, warm_gpu}, gpu_only, settings);
        CHECK(r_turn1.ok && r_turn1.model == "qwen3.5-oga-hipep:9b");

        // 6c. Two OGA GPUs at ctx=2048 (one warm, one cold): both stay eligible and warm GPU serves clamped.
        auto cold_gpu2 = make_candidate("qwen3.5-oga-hipep:4b", "gpu", "4B", true, false, true, true, 2048, true, false, false);
        cold_gpu2.context_fit = CandidateContextFit{ContextCheckSource::Estimated, 500, std::nullopt, ""};
        const auto r_both_gpu = select_route(big_out, std::nullopt, {warm_gpu, cold_gpu2}, gpu_only, settings);
        CHECK(r_both_gpu.ok && r_both_gpu.model == "qwen3.5-oga-hipep:9b");

        // 6d. Cold OGA GPU with larger context (8192) fits full 4096, so Tier-1C prefers it over capped 2048 GPU.
        auto cold_gpu_big = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 8192, true, false, false);
        const auto r_big_ctx = select_route(big_out, std::nullopt, {warm_gpu, cold_gpu_big}, gpu_only, settings);
        CHECK(r_big_ctx.ok && r_big_ctx.model == "qwen3.5-oga-hipep:9b");
        CHECK(r_big_ctx.evaluations[0].rejected_reason == "output_capped");

        // 6e. Overflow-safety: huge requested_output_tokens clamps safely without signed overflow.
        RequestSignals huge_out;
        huge_out.estimated_prompt_tokens = 500;
        huge_out.requested_output_tokens = std::numeric_limits<long long>::max();
        CHECK(select_route(huge_out, std::nullopt, {cold_gpu_big}, {}, settings).ok);

        // 6f. Estimated boundary: prompt fitting (< context_length - 1) passes even if max_tokens exceeds remaining;
        //     mixed pool prefers the full-fit candidate over the capped one; prompt >= context_length - 1 fails.
        auto cold_gpu_plain = make_candidate("qwen3.5-oga-hipep:4b", "gpu", "4B", true, false, true, true, 2048, true, false, false);
        RequestSignals cap_ok{.estimated_prompt_tokens = 500, .requested_output_tokens = 1547};
        RequestSignals cap_over{.estimated_prompt_tokens = 500, .requested_output_tokens = 1548};
        CHECK(select_route(cap_ok, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
        CHECK(select_route(cap_over, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
        const auto r_pref = select_route(cap_over, std::nullopt, {cold_gpu_plain, cold_gpu_big}, {}, settings);
        CHECK(r_pref.ok && r_pref.model == "qwen3.5-oga-hipep:9b");
        CHECK(r_pref.evaluations[0].rejected_reason == "output_capped");
        RequestSignals prompt_at_2046{.estimated_prompt_tokens = 2046};
        RequestSignals prompt_at_2047{.estimated_prompt_tokens = 2047};
        CHECK(select_route(prompt_at_2046, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
        CHECK(!select_route(prompt_at_2047, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
    }
}

void test_wp71_capability_routing() {
    std::printf("WP-71 capability routing and exclusions\n");
    const RouteSettings settings;
    const DecisionAnswer hard{Difficulty::Hard, 0.9, false, 0.1};
    const DecisionAnswer easy_bg{Difficulty::Easy, 0.9, true, 0.9};
    const DecisionAnswer easy_fg{Difficulty::Easy, 0.9, false, 0.1};

    // A: Capability tier beats parameter size and insertion order.
    {
        const auto q4 = make_candidate("qwen4:35b-a3b", "npu", "35B-A3B", false, false, true, true, 131072);
        const auto q36 = make_candidate("qwen3.6-moe:35b-a3b", "npu", "35B", false, false, true, true, 32768);
        const auto step = make_candidate("step3.5-flash-oga-hipep:196b-a11b", "gpu", "196B-A11B", false, false, true, true, 32768);
        const RequestSignals sig{.stream = true, .estimated_prompt_tokens = 120};
        for (const auto& dec : {std::optional<DecisionAnswer>(hard), std::optional<DecisionAnswer>(std::nullopt)}) {
            const auto r1 = select_route(sig, dec, {q4, q36}, {}, settings);
            const auto r2 = select_route(sig, dec, {q36, q4}, {}, settings);
            CHECK(r1.ok && r1.model == "qwen4:35b-a3b" && r2.ok && r2.model == "qwen4:35b-a3b");
            const auto r3 = select_route(sig, dec, {q4, step}, {}, settings);
            const auto r4 = select_route(sig, dec, {step, q4}, {}, settings);
            CHECK(r3.ok && r3.model == "qwen4:35b-a3b" && r4.ok && r4.model == "qwen4:35b-a3b");
        }
        // Equal tier (Tier 0): larger usable context wins for sustained / reliable work.
        const auto q38_4k = make_candidate("qwen3.8-mtp:27b", "npu", "27B", false, false, true, true, 4096);
        const auto r_ctx1 = select_route(sig, std::nullopt, {q38_4k, q4}, {}, settings);
        const auto r_ctx2 = select_route(sig, std::nullopt, {q4, q38_4k}, {}, settings);
        CHECK(r_ctx1.ok && r_ctx1.model == "qwen4:35b-a3b");
        CHECK(r_ctx2.ok && r_ctx2.model == "qwen4:35b-a3b");
    }

    // B: Transport (stream), 512/513 threshold, and busy weaker tier do not override capability tier;
    //    same-tier busy peer still bypasses in both directions; only text-only tool-free history-free
    //    D3 easy+background enters fast mode.
    {
        auto t3_npu = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 32768, true, false, true);
        auto t1_gpu = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 32768, true, false, false);
        DeviceState dev;
        dev.warm_npu_tag = t3_npu.tag;
        dev.warm_gpu_tag = t1_gpu.tag;
        dev.default_tag = t3_npu.tag;

        RequestSignals s_on{.stream = true, .estimated_prompt_tokens = 120};
        RequestSignals s_off{.stream = false, .estimated_prompt_tokens = 120};
        RequestSignals s_512{.stream = false, .estimated_prompt_tokens = 512};
        RequestSignals s_513{.stream = false, .estimated_prompt_tokens = 513};
        CHECK(select_route(s_on, std::nullopt, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);
        CHECK(select_route(s_off, std::nullopt, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);
        CHECK(select_route(s_512, std::nullopt, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);
        CHECK(select_route(s_513, std::nullopt, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);

        // Busy stronger tier (GPU Tier 1) cannot be preempted by warm idle weaker tier (NPU Tier 3).
        DeviceState gpu_busy = dev;
        gpu_busy.gpu_busy = true;
        CHECK(select_route(s_on, std::nullopt, {t3_npu, t1_gpu}, gpu_busy, settings, "gpu_busy").model == t1_gpu.tag);

        // Same-tier equal-context warm peers bypass busy device in both directions.
        auto t1_npu = make_candidate("qwen3.5:9b", "npu", "9B", true, false, true, true, 32768, true, true, true);
        DeviceState same_npu_busy;
        same_npu_busy.npu_busy = true;
        same_npu_busy.warm_npu_tag = t1_npu.tag;
        same_npu_busy.warm_gpu_tag = t1_gpu.tag;
        CHECK(select_route(s_on, std::nullopt, {t1_npu, t1_gpu}, same_npu_busy, settings, "npu_busy").model == t1_gpu.tag);
        DeviceState same_gpu_busy = same_npu_busy;
        same_gpu_busy.npu_busy = false;
        same_gpu_busy.gpu_busy = true;
        CHECK(select_route(s_on, std::nullopt, {t1_npu, t1_gpu}, same_gpu_busy, settings, "gpu_busy").model == t1_npu.tag);

        // Non-streaming plain text with D3 easy + background enters fast mode -> Tier 3;
        // interactive streaming (s_on) never enters fast mode (avoids turn-1 Fast -> turn-2 Reliable switch) and skips d3.
        CHECK(decision_can_change_winner(s_off, {t3_npu, t1_gpu}, dev, settings));
        CHECK(select_route(s_off, easy_bg, {t3_npu, t1_gpu}, dev, settings).model == t3_npu.tag);
        CHECK(select_route(s_off, easy_fg, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);
        CHECK(!decision_can_change_winner(s_on, {t3_npu, t1_gpu}, dev, settings));
        CHECK(select_route(s_on, easy_bg, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);
        CHECK(select_route(s_on, easy_fg, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);
        // Optional tools disqualify fast mode even when non-streaming -> D3 cannot change winner.
        RequestSignals with_opt_tools = s_off;
        with_opt_tools.has_tools = true;
        CHECK(!decision_can_change_winner(with_opt_tools, {t3_npu, t1_gpu}, dev, settings));
        CHECK(select_route(with_opt_tools, easy_bg, {t3_npu, t1_gpu}, dev, settings).model == t1_gpu.tag);

        // Rule 1 (residency preference on continuations): when has_history is true, equal-tier equal-window ties prefer warm over idle
        // so non-cooperating literal-"auto" clients do not hop to a cold idle peer and recompute full KV.
        auto t1_npu_cold = make_candidate("qwen3.5:9b", "npu", "9B", true, false, true, true, 32768, true, false, false);
        auto t1_gpu_warm = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 32768, true, true, false);
        DeviceState cont_gpu_busy;
        cont_gpu_busy.gpu_busy = true;
        cont_gpu_busy.warm_gpu_tag = t1_gpu_warm.tag;
        RequestSignals fresh_turn{.stream = true, .estimated_prompt_tokens = 120};
        RequestSignals cont_turn{.stream = true, .estimated_prompt_tokens = 400};
        cont_turn.has_history = true;
        cont_turn.requires_multi_turn = true;
        CHECK(select_route(fresh_turn, std::nullopt, {t1_npu_cold, t1_gpu_warm}, cont_gpu_busy, settings, "gpu_busy").model == t1_npu_cold.tag);
        CHECK(select_route(cont_turn, std::nullopt, {t1_npu_cold, t1_gpu_warm}, cont_gpu_busy, settings, "gpu_busy").model == t1_gpu_warm.tag);

        // A warm weaker tier must not keep a continuation from a stronger tier,
        // whether the stronger candidate's device is idle or busy.
        // Same-tier context remains ahead of warm: a resident short-window model
        // must not hide a cold long-window peer on a continuation.
        auto cold_long = t1_npu_cold;
        cold_long.context_length = 65536;
        auto warm_short = t1_gpu;
        warm_short.context_length = 32768;
        DeviceState only_warm_short;
        only_warm_short.warm_gpu_tag = warm_short.tag;
        CHECK(select_route(cont_turn, std::nullopt, {warm_short, cold_long}, only_warm_short, settings).model == cold_long.tag);

        // Warm idle Tier 3 must not beat a cold Tier 1 on a literal-Auto continuation,
        // whether the Tier 1 device is idle or busy.
        for (bool stronger_busy : {false, true}) {
            DeviceState stronger_state;
            stronger_state.warm_npu_tag = t3_npu.tag;
            stronger_state.default_tag = t3_npu.tag;
            stronger_state.npu_busy = false;
            stronger_state.gpu_busy = stronger_busy;
            CHECK(select_route(cont_turn, std::nullopt, {t3_npu, t1_gpu}, stronger_state,
                               settings, stronger_busy ? "gpu_busy" : "winner_fixed").model == t1_gpu.tag);
        }

        // Mixed Core + reviewed HiPEP pool (SOL-01 three-candidate case):
        // Within the reviewed subset, Tier 0 qwen4-oga-hipep dominates warm/default Tier 3
        // gemma3-oga-hipep on non-Fast continuations; the reduced pool then runs legacy
        // Core vs reviewed selection so neither is Gemma picked nor is Core demoted.
        {
            auto core = make_candidate("qwen4-core:35b-a3b", "npu", "35B-A3B", false, false, true, true, 131072, true);
            core.backend = "core";
            auto hipep_t0 = make_candidate("qwen4-oga-hipep:35b-a3b", "gpu", "35B-A3B", false, false, true, true, 131072, true);
            auto hipep_t3 = make_candidate("gemma3-oga-hipep:4b", "gpu", "4B", true, false, false, false, 16384, true, true, true);
            DeviceState mixed_default;
            mixed_default.warm_gpu_tag = hipep_t3.tag;
            mixed_default.default_tag = hipep_t3.tag;
            const auto r_cont = select_route(cont_turn, std::nullopt, {core, hipep_t0, hipep_t3}, mixed_default, settings);
            CHECK(r_cont.ok && r_cont.model == core.tag);
            // Even when Core is on GPU alongside both HiPEP candidates, warm/default Tier 3 never wins continuation.
            auto core_gpu = core;
            core_gpu.device = "gpu";
            const auto r_cont_gpu = select_route(cont_turn, std::nullopt, {core_gpu, hipep_t0, hipep_t3}, mixed_default, settings);
            CHECK(r_cont_gpu.ok && r_cont_gpu.model != hipep_t3.tag);
            // On a non-streaming turn-1 Fast decision, Tier 3 becomes the reviewed representative and sole warm wins.
            CHECK(decision_can_change_winner(s_off, {core, hipep_t0, hipep_t3}, mixed_default, settings));
            const auto r_fast_mixed = select_route(s_off, easy_bg, {core, hipep_t0, hipep_t3}, mixed_default, settings);
            CHECK(r_fast_mixed.ok && r_fast_mixed.model == hipep_t3.tag);
            // A warm/default Core candidate is never demoted behind a Tier 3 HiPEP peer.
            DeviceState core_warm;
            core_warm.warm_npu_tag = core.tag;
            core_warm.default_tag = core.tag;
            auto hipep_t3_cold = hipep_t3;
            hipep_t3_cold.warm = false;
            hipep_t3_cold.is_default = false;
            const auto r_core_keep = select_route(cont_turn, std::nullopt, {core, hipep_t3_cold}, core_warm, settings);
            CHECK(r_core_keep.ok && r_core_keep.model == core.tag);

            // Distinguishing fixture for decision_can_change_winner on mixed pools (SOL-FU-05):
            // gpt-oss-oga-hipep:120b (Tier 2) is BOTH largest and sole warm/default, so pure
            // legacy scoring would keep it for every d3 outcome (can_change == false). With the
            // mixed reducer, Reliable eliminates it in favor of Tier 0 qwen4-oga-hipep while
            // Fast keeps it, so decision_can_change_winner must return true.
            auto hipep_t2_120b = make_candidate("gpt-oss-oga-hipep:120b", "gpu", "120B", false, false, true, true, 131072, true, true, true);
            DeviceState big_t2_warm;
            big_t2_warm.warm_gpu_tag = hipep_t2_120b.tag;
            big_t2_warm.default_tag = hipep_t2_120b.tag;
            CHECK(decision_can_change_winner(s_off, {core, hipep_t0, hipep_t2_120b}, big_t2_warm, settings));
            CHECK(select_route(s_off, easy_fg, {core, hipep_t0, hipep_t2_120b}, big_t2_warm, settings).model == core.tag);
            CHECK(select_route(s_off, easy_bg, {core, hipep_t0, hipep_t2_120b}, big_t2_warm, settings).model == hipep_t2_120b.tag);
        }
    }

    // C: Dedicated and single-turn packages are excluded from conversational Auto even on turn 1
    //    and from aggregate_auto_capabilities.
    {
        auto flash = make_candidate("qwen3vl-flash:4b", "npu", "4B", true, false, false, false, 4096);
        flash.single_turn = true;
        auto trans = make_candidate("translategemma:4b", "npu", "4B", true, false, false, false, 8192);
        const RequestSignals turn1{.stream = true, .estimated_prompt_tokens = 32};
        CHECK(!select_route(turn1, hard, {flash}, {}, settings).ok);
        CHECK(!select_route(turn1, hard, {trans}, {}, settings).ok);
        const auto agg = aggregate_auto_capabilities({flash, trans});
        CHECK(!agg.completion && !agg.vision && agg.context_length == 0);
    }

    // Q2: Agent-class request (tool history) with only Tier 3 candidate(s) succeeds with rule="agent-below-target",
    //     including singleton.
    {
        const ojson tool_hist_req = {
            {"messages", {
                {{"role", "user"}, {"content", "Check weather"}},
                {{"role", "assistant"}, {"content", nullptr}, {"tool_calls", {{
                    {"id", "call_1"}, {"type", "function"}, {"function", {{"name", "weather"}, {"arguments", "{}"}}}
                }}}},
                {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "Sunny"}}
            }}
        };
        const auto sig = extract_request_signals(tool_hist_req, /*tools_effective=*/false);
        const auto t3_a = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 16384);
        const auto t3_b = make_candidate("qwen3vl-it:4b", "npu", "4B", true, false, true, true, 8192);
        const auto r_single = select_route(sig, std::nullopt, {t3_a}, {}, settings, "single_candidate");
        CHECK(r_single.ok && r_single.model == "qwen3.5:4b" && r_single.rule == "agent-below-target");
        const auto r_multi = select_route(sig, std::nullopt, {t3_b, t3_a}, {}, settings, "winner_fixed");
        CHECK(r_multi.ok && r_multi.model == "qwen3.5:4b" && r_multi.rule == "agent-below-target");
        auto has_reason = [](const RouteResult& r, std::string_view expected) {
            return std::find(r.reasons.begin(), r.reasons.end(), expected) != r.reasons.end();
        };
        CHECK(has_reason(r_single, "class:agent"));
        CHECK(has_reason(r_single, "selected_tier:tier3"));
        CHECK(has_reason(r_single, "fallback:agent_below_target"));
        CHECK(has_reason(r_single, "agent_signal:tool_history"));
        CHECK(!decision_can_change_winner(sig, {t3_b, t3_a}, {}, settings));
    }

    // Complete 95-tag disposition snapshot (9/25/14/32/15) + non-scoped backend isolation.
    {
        const std::vector<std::string_view> t0 = {
            "qwen3.8-mtp:27b", "qwen3.8-dflash2:27b", "qwen4:35b-a3b", "qwen4-lowmem:35b-a3b",
            "qwen4-dflash2:35b-a3b", "qwen4-lowmem-dflash2:35b-a3b", "qwen4-oga-hipep:35b-a3b",
            "qwen3.8-oga-hipep:27b", "qwen3.8-flash-next-oga-hipep:125b-a6b",
        };
        const std::vector<std::string_view> t1 = {
            "minicpm5:15b-a2.5b", "inkling-2:mini", "inkling-2-dflash2:mini", "gemma4-it:12b",
            "gemma4-it:26b-a4b", "qwen3.5:9b", "qwen3.5-dflash2:9b", "ornith1.5:9b", "ornith1.5-dflash:9b",
            "qwen3.6-moe:35b-a3b", "qwen3.5-oga-hipep:9b",
            "qwen3.5-oga-hipep:35b-a3b", "qwen3.5-oga-hipep:122b-a10b", "qwen3.6-oga-hipep:27b",
            "qwen3.6-oga-hipep:35b-a3b", "gemma4-it-oga-hipep:12b", "gemma4-it-oga-hipep:26b-a4b",
            "laguna2.1-oga-hipep:33b-a3b", "laguna2.1-oga-hipep:118b-a8b",
            "nemotron3.5-lightning-oga-hipep:30b-a3b", "step3.5-flash-oga-hipep:196b-a11b",
            "flint1.1:40b-a2.5b", "minicpm-v-4.7-moe:35b-a3b", "muse-glimmer1.5:30b",
            "muse-glimmer1.5-dflash2:30b",
        };
        const std::vector<std::string_view> t2 = {
            "gemma4-it:e4b", "nemotron3.5-bolt:e4b", "nemotron3.5-bolt-dflash:e4b", "gemma4-mtp:e4b",
            "llama3.1:8b", "deepseek-r1:8b", "deepseek-r1-0528:8b", "qwen3:8b", "gpt-oss:20b",
            "gpt-oss-sg:20b", "qwen2.5-it-oga-hipep:14b", "qwen2.5-coder-it-oga-hipep:14b",
            "gpt-oss-oga-hipep:120b", "bonsai:8b",
        };
        const std::vector<std::string_view> t3 = {
            "exaone3.5:2.4b", "exaone3.5-q80:2.4b", "nanbeige4.1:3b","qwen3vl-it:4b", "gemma4-it:e2b", "qwen3.5:0.8b", "qwen3.5:2b",
            "qwen3.5:4b", "qwen3.5-dflash2:4b", "minicpm-v-4.7:1b", "minicpm-v-4.7-bf16:1b",
            "minicpm-v-4.7-q80:1b", "lfm2:1.2b", "lfm2:2.6b", "lfm2.5-it:1.2b", "lfm2.5-tk:2.6b", "lfm3:1.7b",
            "lfm3-dspark:1.7b", "lfm2.5-tk:1.2b", "phi4-mini-it:4b", "gemma3:1b", "gemma3:4b",
            "llama3.2:1b", "llama3.2:3b", "qwen3:0.6b", "qwen3:1.7b", "qwen3:4b", "qwen3-tk:4b",
            "qwen3-it:4b", "qwen2.5-it:3b", "qwen2.5vl-it:3b", "gemma3-oga-hipep:4b",
            "minicpm-v-4.7-oga-hipep:1b",
        };
        const std::vector<std::string_view> excl = {
            "hy-mt2-flash:1.8b", "hy-mt3-flash:1.8b", "hy-memory:30b-a3b", "qwen3vl-flash:4b",
            "nemotron3.5-bolt-dflash-flash:e4b", "gemma4e-mtp-flash:e4b", "gemma4e-flash:e2b",
            "gemma4e-flash:e4b", "minicpm-ocr:1.0",
            "lfm2-trans:2.6b", "translategemma:4b", "medgemma:4b", "medgemma1.5:4b",
            "sweep-next-edit:0.5b", "sweep-next-edit:1.5b",
        };
        CHECK(t0.size() == 9 && t1.size() == 25 && t2.size() == 14 && t3.size() == 33 && excl.size() == 15);
        auto backend_for = [](std::string_view tag) {
            return tag.find("-oga-hipep:") != std::string_view::npos ? "oga-hipep" : "flm";
        };
        for (auto tag : t0) CHECK(capability_tier_for(tag, backend_for(tag)) == CapabilityTier::Tier0);
        for (auto tag : t1) CHECK(capability_tier_for(tag, backend_for(tag)) == CapabilityTier::Tier1);
        for (auto tag : t2) CHECK(capability_tier_for(tag, backend_for(tag)) == CapabilityTier::Tier2);
        for (auto tag : t3) CHECK(capability_tier_for(tag, backend_for(tag)) == CapabilityTier::Tier3);
        for (auto tag : excl) CHECK(capability_tier_for(tag, backend_for(tag)) == CapabilityTier::Excluded);
        // No substring / prefix promotion and no grading for non-scoped backends (e.g. core).
        CHECK(capability_tier_for("qwen4:35b-a3b-custom", "flm") == CapabilityTier::Unranked);
        CHECK(capability_tier_for("qwen4:35b-a3b", "core") == CapabilityTier::Unranked);
        CHECK(capability_tier_for("minicpm5:2b", "flm") == CapabilityTier::Unranked);
    }

    // Forced tool choice (extracted from validated JSON) vs optional tools vs plain assistant history + fast mode skipping context tie-break.
    {
        const ojson plain_req = {{"messages", {{{"role", "user"}, {"content", "SECRET_PROMPT_42"}}}}};
        const ojson req_required = {{"messages", plain_req["messages"]}, {"tool_choice", "required"}};
        const ojson req_named_fn = {{"messages", plain_req["messages"]},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "lookup"}}}}}};
        const ojson req_auto_tc = {{"messages", plain_req["messages"]}, {"tool_choice", "auto"}};

        const auto sig_req = extract_request_signals(req_required, /*tools_effective=*/true);
        const auto sig_fn = extract_request_signals(req_named_fn, /*tools_effective=*/true);
        CHECK(sig_req.has_forced_tool_choice && !sig_req.has_tool_history);
        CHECK(sig_fn.has_forced_tool_choice && !sig_fn.has_tool_history);
        CHECK(classify_request(sig_req, easy_bg) == RequestClass::Agent);
        CHECK(classify_request(sig_fn, easy_bg) == RequestClass::Agent);

        const auto sig_opt = extract_request_signals(req_auto_tc, /*tools_effective=*/true);
        CHECK(!sig_opt.has_forced_tool_choice && sig_opt.has_tools);
        CHECK(classify_request(sig_opt, easy_bg) == RequestClass::ReliableDefault);
        CHECK(classify_request(sig_opt, hard) == RequestClass::Demanding);

        // tools_effective=false (e.g. tool_choice=none) never sets has_forced_tool_choice.
        CHECK(!extract_request_signals(req_required, /*tools_effective=*/false).has_forced_tool_choice);

        // Plain assistant message sets has_history (blocks fast mode) but NOT has_tool_history (not Agent).
        const ojson plain_hist = {{"messages", {
            {{"role", "user"}, {"content", "Hi"}},
            {{"role", "assistant"}, {"content", "Hello!"}},
            {{"role", "user"}, {"content", "Thanks"}},
        }}};
        const auto sig_hist = extract_request_signals(plain_hist, false);
        CHECK(sig_hist.has_history && sig_hist.requires_multi_turn && !sig_hist.has_tool_history);
        CHECK(classify_request(sig_hist, easy_bg) == RequestClass::ReliableDefault);

        // Fast mode skips window tie-break (warm 4K beats cold 32K within Tier 3), while reliable uses window.
        const auto t3_warm_4k = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 4096, true, true, true);
        const auto t3_cold_32k = make_candidate("qwen3.5:2b", "npu", "2B", true, false, true, true, 32768, true, false, false);
        DeviceState dev_t3;
        dev_t3.warm_npu_tag = t3_warm_4k.tag;
        const auto sig_plain = extract_request_signals(plain_req, false);
        CHECK(decision_can_change_winner(sig_plain, {t3_warm_4k, t3_cold_32k}, dev_t3, settings));
        const auto r_fast = select_route(sig_plain, easy_bg, {t3_warm_4k, t3_cold_32k}, dev_t3, settings);
        CHECK(r_fast.ok && r_fast.model == t3_warm_4k.tag && r_fast.rule == "capability-fast");
        const auto r_rel = select_route(sig_plain, easy_fg, {t3_warm_4k, t3_cold_32k}, dev_t3, settings);
        CHECK(r_rel.ok && r_rel.model == t3_cold_32k.tag && r_rel.rule == "capability-reliable");
        // No prompt text ever leaks into reasons.
        for (const auto& reason : r_rel.reasons) {
            CHECK(reason.find("SECRET_PROMPT_42") == std::string::npos);
        }
    }

    // Unranked in mixed pool loses to reviewed target in both reliable and fast;
    // pure non-scoped ("core") pool preserves legacy size/warm behavior.
    {
        const auto t3_rev = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 8192);
        const auto custom_big = make_candidate("custom-giant:99b", "gpu", "99B", true, false, true, true, 131072);
        const RequestSignals plain{.stream = true, .estimated_prompt_tokens = 32};
        CHECK(select_route(plain, std::nullopt, {t3_rev, custom_big}, {}, settings).model == t3_rev.tag);
        CHECK(select_route(plain, easy_bg, {t3_rev, custom_big}, {}, settings).model == t3_rev.tag);

        // Incompatible Tier 0 never beats compatible Tier 3.
        auto t0_no_tools = make_candidate("qwen4:35b-a3b", "npu", "35B-A3B", false, false, /*tools=*/false, true, 131072);
        RequestSignals need_tools{.has_tools = true, .stream = true, .estimated_prompt_tokens = 32};
        CHECK(select_route(need_tools, hard, {t0_no_tools, t3_rev}, {}, settings).model == t3_rev.tag);

        // Pure Core-backend pool preserves legacy behavior (hard-largest, warm-default, 512 threshold).
        auto core_small = make_candidate("core-a:4b", "npu", "4B", true, false, true, true, 16384, true, true, true);
        core_small.backend = "core";
        auto core_big = make_candidate("core-b:9b", "gpu", "9B", true, false, true, true, 16384, true, true, false);
        core_big.backend = "core";
        DeviceState core_dev;
        core_dev.warm_npu_tag = core_small.tag;
        core_dev.warm_gpu_tag = core_big.tag;
        core_dev.default_tag = core_small.tag;
        const auto r_core_hard = select_route(plain, hard, {core_small, core_big}, core_dev, settings);
        CHECK(r_core_hard.ok && r_core_hard.model == core_big.tag && r_core_hard.rule == "hard-largest");
        const auto r_core_easy = select_route(plain, easy_fg, {core_small, core_big}, core_dev, settings);
        CHECK(r_core_easy.ok && r_core_easy.model == core_small.tag && r_core_easy.rule == "warm-default");

        // Mixed dev04 pool (core 35B + oga-hipep Tier 3 4B) also stays on legacy policy so core is not demoted.
        auto core_35b = make_candidate("qwen4-core:35b-a3b", "npu", "35B-A3B", false, false, true, true, 32768);
        core_35b.backend = "core";
        const auto gpu_t3 = make_candidate("gemma3-oga-hipep:4b", "gpu", "4B", true, false, false, false, 16384);
        const auto r_dev04 = select_route(plain, hard, {core_35b, gpu_t3}, {}, settings);
        CHECK(r_dev04.ok && r_dev04.model == core_35b.tag && r_dev04.rule == "hard-largest");

        // Core-only and Core-inclusive pools explicitly remain outside WP-71's reviewed tier
        // table and do not emit agent-below-target (avoiding false warnings on unreviewed Core models).
        RequestSignals forced_agent{.has_tools = true, .has_forced_tool_choice = true, .stream = true, .estimated_prompt_tokens = 32};
        const auto r_core_agent_single = select_route(forced_agent, std::nullopt, {core_small}, {}, settings, "single_candidate");
        CHECK(r_core_agent_single.ok && r_core_agent_single.model == core_small.tag && r_core_agent_single.rule == "single-candidate");
        auto t3_tools = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 32768);
        const auto r_core_agent_mixed = select_route(forced_agent, std::nullopt, {core_35b, t3_tools}, {}, settings);
        CHECK(r_core_agent_mixed.ok && r_core_agent_mixed.model == core_35b.tag && r_core_agent_mixed.rule == "rules-only");
    }
}

void test_wp75_novice_auto_routing() {
    std::printf("WP-75 novice auto routing, 3-tier policy, and CJK estimation\n");
    const RouteSettings settings;
    const DeviceState dev;

    // 1. CJK-aware cold token estimate: ASCII unchanged, non-ASCII ~2 bytes/token (3-byte CJK -> 1.5 tok/char).
    {
        std::string zh;
        for (int i = 0; i < 3000; ++i) zh += "\xE4\xB8\xAD";  // 3000 CJK chars = 9000 UTF-8 bytes
        ojson req_zh = {{"messages", ojson::array({{{"role", "user"}, {"content", zh}}})}};
        const auto sig_zh = extract_request_signals(req_zh, false);
        CHECK(sig_zh.estimated_prompt_tokens == 4504);      // 9000/2 + 4 framing
        CHECK(sig_zh.estimated_prompt_tokens_min == 2254);  // 9000/4 + 4 framing

        std::string ascii(400, 'a');
        ojson req_en = {{"messages", ojson::array({{{"role", "user"}, {"content", ascii}}})}};
        const auto sig_en = extract_request_signals(req_en, false);
        CHECK(sig_en.estimated_prompt_tokens == 104);
        CHECK(sig_en.estimated_prompt_tokens_min == 104);
    }

    // 2. Tier-1A: borderline cold CJK prompt steers to 32K peer when available (0 warnings);
    //    on a sole cold 4K model whose byte/4 floor still fits, passes through with context_estimate_uncertain warning;
    //    when even byte/4 floor overflows OR warm Exact overflows, returns hard 400.
    {
        std::string zh;
        for (int i = 0; i < 3000; ++i) zh += "\xE4\xB8\xAD";  // est=4504, min=2254
        ojson req_zh = {{"messages", ojson::array({{{"role", "user"}, {"content", zh}}})}};
        const auto sig_zh = extract_request_signals(req_zh, false);

        auto cold_4k = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 4096);
        auto cold_32k = make_candidate("qwen3.5:9b", "npu", "9B", true, false, true, true, 32768);
        const auto r_multi = select_route(sig_zh, std::nullopt, {cold_4k, cold_32k}, dev, settings);
        CHECK(r_multi.ok && r_multi.model == "qwen3.5:9b" && r_multi.warnings.empty());

        const auto r_sole_cold = select_route(sig_zh, std::nullopt, {cold_4k}, dev, settings);
        CHECK(r_sole_cold.ok && r_sole_cold.model == "qwen3.5:4b");
        CHECK(r_sole_cold.warnings.size() == 1 &&
              r_sole_cold.warnings[0].find("context_estimate_uncertain:") == 0);

        // Named preview (warnings_out == nullptr) keeps strict rejection without Tier-1A passthrough.
        {
            std::vector<Candidate> named_elig;
            std::vector<CandidateEvaluation> named_evals;
            std::string named_err;
            CHECK(!filter_candidates(sig_zh, {cold_4k}, named_elig, named_evals, named_err));
        }

        // Warm Exact overflow remains a hard 400 rejection naming rendered prompt vs window (never passed through).
        auto warm_4k_over = cold_4k;
        warm_4k_over.warm = true;
        warm_4k_over.context_fit = CandidateContextFit{ContextCheckSource::Exact, 4096, 0, ""};
        const auto r_warm_over = select_route(sig_zh, std::nullopt, {warm_4k_over}, dev, settings);
        CHECK(!r_warm_over.ok && r_warm_over.error_status == 400 &&
              r_warm_over.error_message.find("rendered 4096 tokens vs window 4096") != std::string::npos);

        // Huge CJK prompt where even byte/4 floor (7504) exceeds 4096 -> hard 400 immediately.
        std::string huge_zh;
        for (int i = 0; i < 10000; ++i) huge_zh += "\xE4\xB8\xAD";  // 30000 bytes -> min=7504 > 4096
        ojson req_huge = {{"messages", ojson::array({{{"role", "user"}, {"content", huge_zh}}})}};
        const auto sig_huge = extract_request_signals(req_huge, false);
        const auto r_huge = select_route(sig_huge, std::nullopt, {cold_4k}, dev, settings);
        CHECK(!r_huge.ok && r_huge.error_status == 400);

        // WP-83: a cold model whose load would take a model in use is not passed through on a rough estimate.
        auto in_use_4k = cold_4k;
        in_use_4k.residency_block_reason = "hot_context";
        in_use_4k.residency_block_detail = "resident holds 36000 cached tokens";
        auto free_3k = make_candidate("qwen3.5:2b", "npu", "2B", true, false, true, true, 3000);
        const auto r_skip = select_route(sig_zh, std::nullopt, {in_use_4k, free_3k}, dev, settings);
        CHECK(r_skip.ok && r_skip.model == "qwen3.5:2b");
        const auto r_in_use = select_route(sig_zh, std::nullopt, {in_use_4k}, dev, settings);
        CHECK(!r_in_use.ok && r_in_use.error_status == 400 &&
              r_in_use.error_message.find("eviction blocked by hot-context protection: resident holds 36000 cached tokens") !=
                  std::string::npos);
    }

    // 3. Tier-1B: Anthropic thinking.budget_tokens prefers Qwen3 NPU when installed (0 warnings),
    //    else keeps working with HTTP 200 + thinking_budget_ignored warning (preferring thinking-capable models).
    {
        ojson req = {{"messages", ojson::array({{{"role", "user"}, {"content", "Think carefully."}}})}};
        const auto sig = extract_request_signals(req, false, /*needs_manual_thinking_budget=*/true);
        CHECK(sig.needs_manual_thinking_budget);

        auto qwen3_npu = make_candidate("qwen3:8b", "npu", "8B", false, false, true, true, 32768);
        qwen3_npu.supports_manual_thinking_budget = true;
        auto qwen35 = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 32768);
        auto llama_no_think = make_candidate("llama3.2:3b", "npu", "3B", false, false, true, false, 32768);

        const auto r_with_q3 = select_route(sig, std::nullopt, {qwen35, qwen3_npu}, dev, settings);
        CHECK(r_with_q3.ok && r_with_q3.model == "qwen3:8b" && r_with_q3.warnings.empty() && !r_with_q3.thinking_budget_degraded);

        const auto r_degrade_think = select_route(sig, std::nullopt, {llama_no_think, qwen35}, dev, settings);
        CHECK(r_degrade_think.ok && r_degrade_think.model == "qwen3.5:4b" && r_degrade_think.thinking_budget_degraded);
        CHECK(r_degrade_think.warnings.size() == 1 &&
              r_degrade_think.warnings[0].find("thinking_budget_ignored:") == 0 &&
              r_degrade_think.warnings[0].find("standard reasoning") != std::string::npos);
        CHECK(r_degrade_think.evaluations.size() == 2 &&
              !r_degrade_think.evaluations[0].eligible &&
              r_degrade_think.evaluations[0].rejected_reason == "missing:thinking" &&
              r_degrade_think.evaluations[1].eligible);

        const auto r_degrade_plain = select_route(sig, std::nullopt, {llama_no_think}, dev, settings);
        CHECK(r_degrade_plain.ok && r_degrade_plain.model == "llama3.2:3b" && r_degrade_plain.thinking_budget_degraded);
        CHECK(r_degrade_plain.warnings.size() == 1 &&
              r_degrade_plain.warnings[0].find("does not support thinking") != std::string::npos);
    }

    // 4. Pre-load continue_final_message & logprobs filtering + Tier-2 (400) vs Tier-3 (404 + excluded tags).
    {
        auto gpt_oss = make_candidate("gpt-oss:20b", "npu", "20B", false, false, true, true, 32768);
        gpt_oss.supports_continue_final = false;
        auto qwen35 = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 32768);
        qwen35.supports_logprobs = false;

        ojson cont_req = {
            {"continue_final_message", true},
            {"messages", ojson::array({{{"role", "user"}, {"content", "Hi"}}, {{"role", "assistant"}, {"content", "Sure"}}})}
        };
        const auto sig_cont = extract_request_signals(cont_req, false);
        CHECK(sig_cont.needs_continue_final && sig_cont.requires_multi_turn);
        const auto r_cont_multi = select_route(sig_cont, std::nullopt, {gpt_oss, qwen35}, dev, settings);
        CHECK(r_cont_multi.ok && r_cont_multi.model == "qwen3.5:4b");
        const auto r_cont_sole = select_route(sig_cont, std::nullopt, {gpt_oss}, dev, settings);
        CHECK(!r_cont_sole.ok && r_cont_sole.error_status == 400 &&
              r_cont_sole.error_message.find("continue_final_message") != std::string::npos &&
              r_cont_sole.error_message.find("gpt-oss:20b") != std::string::npos);

        ojson lp_req = {{"logprobs", true}, {"messages", ojson::array({{{"role", "user"}, {"content", "Hi"}}})}};
        const auto sig_lp = extract_request_signals(lp_req, false);
        CHECK(sig_lp.needs_logprobs);
        const auto r_lp_multi = select_route(sig_lp, std::nullopt, {gpt_oss, qwen35}, dev, settings);
        CHECK(r_lp_multi.ok && r_lp_multi.model == "gpt-oss:20b");
        const auto r_lp_sole = select_route(sig_lp, std::nullopt, {qwen35}, dev, settings);
        CHECK(!r_lp_sole.ok && r_lp_sole.error_status == 400 &&
              r_lp_sole.error_message.find("logprobs") != std::string::npos);

        // Tier-3: 0 usable chat models -> 404 naming any excluded specialized/single-turn installed models.
        const auto r_empty_excl = select_route(
            extract_request_signals(ojson{{"messages", ojson::array({{{"role", "user"}, {"content", "Hi"}}})}}, false),
            std::nullopt, {}, dev, settings, {}, {"translategemma:4b", "qwen3vl-flash:4b"});
        CHECK(!r_empty_excl.ok && r_empty_excl.error_status == 404 &&
              r_empty_excl.error_message.find("qwen3vl-flash:4b") != std::string::npos &&
              r_empty_excl.error_message.find("translategemma:4b") != std::string::npos &&
              r_empty_excl.error_message.find("flm pull") != std::string::npos);
    }
}

}  // namespace

int main() {
    {
        using Layout = flm::chat::ToolImageLayout;
        ojson req = ojson::parse(R"({"messages":[{"role":"tool","content":[{"type":"image_url"},{"type":"text","text":"label"}]}]})");
        auto sig = extract_request_signals(req, false);
        CHECK(sig.tool_images == Layout::ordered && !sig.has_tools);
        auto q = make_candidate("q", "npu", "4B", true);
        auto g = q, unverified = q;
        q.tool_images = Layout::ordered;
        g.tool_images = Layout::text_first;
        std::vector<Candidate> eligible;
        std::vector<CandidateEvaluation> eval;
        std::string why;
        CHECK(filter_candidates(sig, {g, unverified, q}, eligible, eval, why));
        CHECK(eligible.size() == 1 && eligible.front().tool_images == Layout::ordered);
        CHECK(!filter_candidates(sig, {g}, eligible, eval, why));
        CHECK(why.find("ordered tool images") != std::string::npos);
        req["messages"][0]["content"].erase(1);
        sig = extract_request_signals(req, false);
        CHECK(filter_candidates(sig, {g, unverified, q}, eligible, eval, why) && eligible.size() == 2);
        req["messages"][0]["role"] = "user";
        CHECK(extract_request_signals(req, true).tool_images == Layout::none);
    }
    // WP-75 failing-first CJK cold estimate check
    {
        std::string zh;
        for (int i = 0; i < 3000; ++i) zh += "\xE4\xB8\xAD";  // 3000 CJK chars = 9000 non-ASCII UTF-8 bytes
        ojson req_zh = {{"messages", ojson::array({{{"role", "user"}, {"content", zh}}})}};
        const auto sig_zh = extract_request_signals(req_zh, false);
        CHECK(sig_zh.estimated_prompt_tokens >= 4500);

        std::string ascii(400, 'a');
        ojson req_en = {{"messages", ojson::array({{{"role", "user"}, {"content", ascii}}})}};
        const auto sig_en = extract_request_signals(req_en, false);
        CHECK(sig_en.estimated_prompt_tokens == 104);  // 400/4 + 4 overhead
    }
    test_parameter_size_parsing();
    test_auto_models_list_parsing();
    test_signal_extraction();
    test_d3_state_builder_and_reply_parser();
    test_q2_capability_aggregation();
    test_routing_truth_table();
    test_r2t2_direct_chat_and_auto_exclusion();
    test_single_turn_filtering();
    test_wp57_per_candidate_context_fit();
    test_wp71_capability_routing();
    test_wp75_novice_auto_routing();
    // WP-76 multi-agent / subagent routing matrix: max_output_tokens preference/fallback, hot-context guard, warm-first.
    {
        std::printf("WP-76 multi-agent routing, hot-context guard & warm-first\n");
        const RouteSettings settings;
        // 1. max_output_tokens cap prefers unblocked full-fit candidate; falls back to capped instead of 400 when sole.
        {
            auto c_small_out = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 32768, true, true, true);
            c_small_out.max_output_tokens = 2048;
            auto c_big_out = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 32768, true, false, false);
            c_big_out.max_output_tokens = 8192;
            RequestSignals sig;
            sig.estimated_prompt_tokens = 128;
            sig.requested_output_tokens = 4096;
            const auto r = select_route(sig, std::nullopt, {c_small_out, c_big_out}, {}, settings);
            CHECK(r.ok && r.model == "qwen3.5-oga-hipep:9b");
            CHECK(r.evaluations[0].rejected_reason == "output_capped");
            const auto r_sole = select_route(sig, std::nullopt, {c_small_out}, {}, settings);
            CHECK(r_sole.ok && r_sole.model == "qwen3.5:4b");
            // When the bigger candidate is blocked by hot-context protection, the warm capped resident still serves.
            c_big_out.residency_block_reason = "hot_context";
            const auto r_prot = select_route(sig, std::nullopt, {c_small_out, c_big_out}, {}, settings);
            CHECK(r_prot.ok && r_prot.model == "qwen3.5:4b");
            CHECK(r_prot.evaluations[1].rejected_reason == "residency:hot_context");
        }
        // 2. Single-slot warm >=32k Parent + short/easy auto subagent burst: displacing cold candidate is blocked.
        {
            auto parent_warm = make_candidate("qwen3.5:9b", "npu", "9B", true, false, true, true, 65536, true, true, true);
            auto small_cold = make_candidate("qwen3.5:2b", "npu", "2B", true, false, true, true, 32768, true, false, false);
            small_cold.residency_block_reason = "hot_context";
            small_cold.residency_block_detail = "Cannot unload 'qwen3.5:9b': 40000 cached tokens";
            DeviceState dev;
            dev.warm_npu_tag = "qwen3.5:9b";
            dev.default_tag = "qwen3.5:9b";
            RequestSignals fast_sub;
            fast_sub.estimated_prompt_tokens = 64;
            const auto r = select_route(fast_sub, DecisionAnswer{Difficulty::Easy, 0.99, true, 0.95},
                                        {parent_warm, small_cold}, dev, settings);
            CHECK(r.ok && r.model == "qwen3.5:9b");
            CHECK(r.evaluations[1].rejected_reason == "residency:hot_context");
        }
        // 3. Dual-slot GPU Parent >=32k (Slot 1) + idle NPU subagent peer (Slot 0) + blocked 3rd GPU candidate.
        {
            auto gpu_parent = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 65536, true, true, true);
            auto npu_sub = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 32768, true, true, false);
            auto gpu_cold = make_candidate("gemma4-it-oga-hipep:12b", "gpu", "12B", true, false, true, true, 65536, true, false, false);
            gpu_cold.residency_block_reason = "hot_context";
            DeviceState dev;
            dev.warm_gpu_tag = gpu_parent.tag;
            dev.warm_npu_tag = npu_sub.tag;
            dev.gpu_busy = true;
            RequestSignals sub_req;
            sub_req.estimated_prompt_tokens = 128;
            const auto r_fast = select_route(sub_req, DecisionAnswer{Difficulty::Easy, 0.95, true, 0.95},
                                             {gpu_parent, npu_sub, gpu_cold}, dev, settings);
            CHECK(r_fast.ok && r_fast.model == npu_sub.tag);
            CHECK(r_fast.evaluations[2].rejected_reason == "residency:hot_context");
        }
        // 4. Both slots warm >=32k + subagent needing unloaded vision model -> all candidates disqualified.
        {
            auto npu_text = make_candidate("qwen3:8b", "npu", "8B", false, false, true, true, 32768, true, true, true);
            auto gpu_vision_cold = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 65536, true, false, false);
            gpu_vision_cold.residency_block_reason = "hot_context";
            gpu_vision_cold.residency_block_detail = "resident holds 36000 cached tokens";
            RequestSignals img_sub;
            img_sub.has_image = true;
            img_sub.estimated_prompt_tokens = 256;
            const auto r = select_route(img_sub, std::nullopt, {npu_text, gpu_vision_cold}, {}, settings);
            CHECK(!r.ok);
            CHECK(r.evaluations[0].rejected_reason == "missing:vision");
            CHECK(r.evaluations[1].rejected_reason == "residency:hot_context");
            // WP-83: the refusal names the model in use also when another candidate lacks a feature.
            CHECK(r.error_message.find("vision/image") != std::string::npos);
            CHECK(r.error_message.find("eviction blocked by hot-context protection: resident holds 36000 cached tokens") !=
                  std::string::npos);
            // No candidate could serve audio even with nothing loaded, so the protection is not to blame.
            RequestSignals audio_sub;
            audio_sub.has_audio = true;
            audio_sub.estimated_prompt_tokens = 256;
            const auto r_audio = select_route(audio_sub, std::nullopt, {npu_text, gpu_vision_cold}, {}, settings);
            CHECK(!r_audio.ok);
            CHECK(r_audio.error_message.find("hot-context protection") == std::string::npos);
        }
        // 5. Cold candidate whose load-time context ceiling is below server --ctx-len is disqualified
        //    via residency:context_limit instead of being clamped and selected only to 400 at load time.
        {
            auto mtp_cold = make_candidate("qwen3.8-mtp:27b", "npu", "27B", true, false, true, true, 32768, true, false, false);
            mtp_cold.residency_block_reason = "context_limit";
            mtp_cold.residency_block_detail = "Requested context length 32768 exceeds maximum supported context length 16377.";
            auto q35_warm = make_candidate("qwen3.5:9b", "npu", "9B", true, false, true, true, 32768, true, true, true);
            DeviceState dev;
            dev.warm_npu_tag = q35_warm.tag;
            dev.default_tag = q35_warm.tag;
            RequestSignals req;
            req.estimated_prompt_tokens = 128;
            const auto r = select_route(req, std::nullopt, {mtp_cold, q35_warm}, dev, settings);
            CHECK(r.ok && r.model == q35_warm.tag);
            CHECK(r.evaluations[0].rejected_reason == "residency:context_limit");
            const auto only_ctx = select_route(req, std::nullopt, {mtp_cold}, DeviceState{}, settings);
            CHECK(!only_ctx.ok);
            CHECK(only_ctx.error_message.find("context limit exceeded") != std::string::npos);
            CHECK(only_ctx.error_message.find("hot-context protection") == std::string::npos);
            auto hot_cold = make_candidate("gemma3:4b", "npu", "4B", true, false, true, true, 32768, true, false, false);
            hot_cold.residency_block_reason = "hot_context";
            hot_cold.residency_block_detail = "Cannot unload 'qwen3.5:9b' (40000 cached tokens).";
            const auto both = select_route(req, std::nullopt, {mtp_cold, hot_cold}, DeviceState{}, settings);
            CHECK(!both.ok);
            CHECK(both.error_message.find("context limit exceeded") != std::string::npos);
            CHECK(both.error_message.find("eviction blocked by hot-context protection") != std::string::npos);
        }
    }
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS all auto_route tests\n");
    return 0;
}
