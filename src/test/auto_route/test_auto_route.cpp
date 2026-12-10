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

    // 1. Hard -> largest eligible (9B GPU).
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5:4b";
        const DecisionAnswer hard{Difficulty::Hard, 0.9, false, 0.1};
        const auto r = select_route(simple, hard, {c4_npu, c9_gpu}, dev, settings);
        CHECK(r.ok && r.model == "qwen3.5-oga-hipep:9b" && r.rule == "hard-largest");

        // Hard + background -> hard takes priority!
        const DecisionAnswer hard_bg{Difficulty::Hard, 0.8, true, 0.9};
        const auto r2 = select_route(simple, hard_bg, {c4_npu, c9_gpu}, dev, settings);
        CHECK(r2.ok && r2.model == "qwen3.5-oga-hipep:9b" && r2.rule == "hard-largest");
    }

    // 2. Hard tie on size -> GPU wins over NPU; unknown size loses to known size.
    {
        DeviceState dev;
        const auto unk_gpu = make_candidate("local-gpu:local", "gpu", "local");
        const DecisionAnswer hard{Difficulty::Hard, 0.9, false, 0.0};
        const auto r_tie = select_route(simple, hard, {c4_npu, c4_gpu, unk_gpu}, dev, settings);
        CHECK(r_tie.ok && r_tie.model == "gemma3-oga-hipep:4b" && r_tie.rule == "hard-largest");
        // Permuted input order gives identical result.
        const auto r_tie2 = select_route(simple, hard, {unk_gpu, c4_gpu, c4_npu}, dev, settings);
        CHECK(r_tie2.ok && r_tie2.model == r_tie.model && r_tie2.rule == r_tie.rule);
    }

    // 3. Background non-hard -> smallest eligible NPU when idle; warm idle GPU if NPU busy.
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5-oga-hipep:9b";
        const DecisionAnswer bg{Difficulty::Easy, 0.85, true, 0.8};
        const auto r_idle = select_route(simple, bg, {c4_npu, c9_gpu, c1_npu}, dev, settings);
        CHECK(r_idle.ok && r_idle.model == "llama3.2:1b" && r_idle.rule == "background-npu");

        // NPU busy + warm idle GPU -> bypass to warm GPU!
        dev.npu_busy = true;
        const auto r_busy = select_route(simple, bg, {c4_npu, c9_gpu, c1_npu}, dev, settings);
        CHECK(r_busy.ok && r_busy.model == "qwen3.5-oga-hipep:9b" && r_busy.rule == "background-gpu-busy-npu");

        // Both busy -> no bypass!
        dev.gpu_busy = true;
        const auto r_both_busy = select_route(simple, bg, {c4_npu, c9_gpu, c1_npu}, dev, settings);
        CHECK(r_both_busy.ok && r_both_busy.model == "llama3.2:1b" && r_both_busy.rule == "background-npu");
    }

    // 4. Non-hard non-background -> retain eligible warm default; else smallest NPU; else smallest remaining.
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5:4b";
        const DecisionAnswer easy{Difficulty::Easy, 0.9, false, 0.1};
        const auto r = select_route(streamed, easy, {c4_npu, c9_gpu, c1_npu}, dev, settings);
        CHECK(r.ok && r.model == "qwen3.5:4b" && r.rule == "warm-default");

        // Single warm GPU (not NPU) when idle -> keep warm GPU, do not reload NPU.
        DeviceState gpu_only_warm;
        gpu_only_warm.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        gpu_only_warm.default_tag = "qwen3.5-oga-hipep:9b";
        auto c4_cold = c4_npu; c4_cold.warm = false; c4_cold.is_default = false;
        auto c9_warm = c9_gpu; c9_warm.warm = true; c9_warm.is_default = true;
        const auto r_keep = select_route(streamed, easy, {c4_cold, c9_warm}, gpu_only_warm, settings);
        CHECK(r_keep.ok && r_keep.model == "qwen3.5-oga-hipep:9b" && r_keep.rule == "warm-default");

        // Nothing warm -> smallest NPU.
        DeviceState cold;
        auto c9_cold = c9_gpu; c9_cold.warm = false; c9_cold.is_default = false;
        const auto r_cold = select_route(streamed, easy, {c4_cold, c9_cold, c1_npu}, cold, settings);
        CHECK(r_cold.ok && r_cold.model == "llama3.2:1b" && r_cold.rule == "default-npu");

        // GPU-only pool, nothing warm -> smallest GPU.
        const auto r_gpu_only = select_route(streamed, easy, {c9_cold, c4_gpu}, cold, settings);
        CHECK(r_gpu_only.ok && r_gpu_only.model == "gemma3-oga-hipep:4b" && r_gpu_only.rule == "default-smallest");
    }

    // 5. Rules-only path (no decision): tools or long prompt -> hard; non-streamed -> background; busy bypass both directions.
    {
        DeviceState dev;
        dev.warm_npu_tag = "qwen3.5:4b";
        dev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        dev.default_tag = "qwen3.5:4b";

        // Tools -> hard -> 9B GPU, rule "rules-only".
        RequestSignals with_tools = streamed;
        with_tools.has_tools = true;
        const auto r_tools = select_route(with_tools, std::nullopt, {c4_npu, c9_gpu}, dev, settings, "no_decision_model");
        CHECK(r_tools.ok && r_tools.model == "qwen3.5-oga-hipep:9b" && r_tools.rule == "rules-only");

        // Long prompt (>512) -> hard -> 9B GPU, rule "rules-only".
        RequestSignals long_prompt = streamed;
        long_prompt.estimated_prompt_tokens = 600;
        const auto r_long = select_route(long_prompt, std::nullopt, {c4_npu, c9_gpu}, dev, settings, "no_decision_model");
        CHECK(r_long.ok && r_long.model == "qwen3.5-oga-hipep:9b" && r_long.rule == "rules-only");

        // Short streamed, NPU busy, warm idle GPU -> bypass to warm GPU!
        dev.npu_busy = true;
        const auto r_npu_busy = select_route(streamed, std::nullopt, {c4_npu, c9_gpu}, dev, settings, "npu_busy");
        CHECK(r_npu_busy.ok && r_npu_busy.model == "qwen3.5-oga-hipep:9b" && r_npu_busy.rule == "rules-only");

        // Reversed: GPU busy, GPU is default, warm idle NPU -> bypass to warm NPU!
        DeviceState rev;
        rev.gpu_busy = true;
        rev.warm_npu_tag = "qwen3.5:4b";
        rev.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        rev.default_tag = "qwen3.5-oga-hipep:9b";
        auto c4_w = c4_npu; c4_w.is_default = false;
        auto c9_w = c9_gpu; c9_w.is_default = true;
        const auto r_gpu_busy = select_route(streamed, std::nullopt, {c4_w, c9_w}, rev, settings, "gpu_busy");
        CHECK(r_gpu_busy.ok && r_gpu_busy.model == "qwen3.5:4b" && r_gpu_busy.rule == "rules-only");

        // SOL-02: GPU busy + tools/hard -> still bypasses to warm idle NPU rather than queueing behind busy GPU!
        const auto r_gpu_busy_tools = select_route(with_tools, std::nullopt, {c4_w, c9_w}, rev, settings, "gpu_busy");
        CHECK(r_gpu_busy_tools.ok && r_gpu_busy_tools.model == "qwen3.5:4b" && r_gpu_busy_tools.rule == "rules-only");
        CHECK(!decision_can_change_winner(with_tools, {c4_w, c9_w}, rev, settings));

        // SOL-02: NPU busy + tools/hard -> bypasses to warm idle GPU!
        const auto r_npu_busy_tools = select_route(with_tools, std::nullopt, {c4_npu, c9_gpu}, dev, settings, "npu_busy");
        CHECK(r_npu_busy_tools.ok && r_npu_busy_tools.model == "qwen3.5-oga-hipep:9b" && r_npu_busy_tools.rule == "rules-only");
        CHECK(!decision_can_change_winner(with_tools, {c4_npu, c9_gpu}, dev, settings));

        // NPU busy + single-slot (GPU cold) -> do NOT reload GPU for easy turn, stick to warm NPU!
        DeviceState single;
        single.npu_busy = true;
        single.warm_npu_tag = "qwen3.5:4b";
        single.default_tag = "qwen3.5:4b";
        auto c9_cold = c9_gpu; c9_cold.warm = false; c9_cold.is_default = false;
        const auto r_single = select_route(streamed, std::nullopt, {c4_npu, c9_cold}, single, settings, "npu_busy");
        CHECK(r_single.ok && r_single.model == "qwen3.5:4b" && r_single.rule == "rules-only");
    }

    // 6. Single eligible candidate skips d3.
    {
        DeviceState dev;
        CHECK(!decision_can_change_winner(streamed, {c4_npu}, dev, settings));
        CHECK(decision_can_change_winner(streamed, {c4_npu, c9_gpu}, dev, settings));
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
    CHECK(!allows_direct_chat_model(false, "d3"));
    CHECK(!allows_direct_chat_model(false, "whisper-v3"));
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
    const auto largest = select_route(single, hard, {qwen, flash}, {}, {});
    CHECK(largest.ok && largest.model == flash.tag && largest.rule == "hard-largest");
    CHECK(select_route(single, hard, {flash}, {}, {}).ok);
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
    for (const auto& body : {history, continuation}) {
        const auto signals = extract_request_signals(body, false);
        CHECK(signals.requires_multi_turn);
        const auto routed = select_route(signals, hard, {qwen, flash}, {}, {});
        CHECK(routed.ok && routed.model == qwen.tag && routed.rule == "single-candidate");
        const auto only_flash = select_route(signals, hard, {flash}, {}, {});
        CHECK(!only_flash.ok && only_flash.error_message.find("multi-turn") != std::string::npos);
        CHECK(only_flash.evaluations.size() == 1 && !only_flash.evaluations.front().eligible &&
              only_flash.evaluations.front().rejected_reason == "missing:multi_turn");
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
    test_parameter_size_parsing();
    test_auto_models_list_parsing();
    test_signal_extraction();
    test_d3_state_builder_and_reply_parser();
    test_q2_capability_aggregation();
    test_routing_truth_table();
    test_r2t2_direct_chat_and_auto_exclusion();
    test_single_turn_filtering();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS all auto_route tests\n");
    return 0;
}
