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
        // Native NPU ("flm") caps decode at MAX_L (finish_reason="length") instead of returning 400:
        // both estimated and exact (offered 34 >= 1) remain eligible, reporting max_output_tokens=34.
        CHECK(select_route(sig, std::nullopt, {c4}, dev, settings).ok);
        c4.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, offered_output_tokens({2014, 4, 4, 2048, 2048, false}), ""};
        const auto r_npu_cap = select_route(sig, std::nullopt, {c4}, dev, settings);
        CHECK(r_npu_cap.ok && r_npu_cap.evaluations[0].max_output_tokens == 34);
        // NPU still rejects when prompt leaves 0 output tokens (offered == 0).
        c4.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2048, offered_output_tokens({2048, 4, 4, 2048, 2048, false}), ""};
        CHECK(!select_route(sig, std::nullopt, {c4}, dev, settings).ok);
        // Strict OGA ("oga-hipep") enforces prompt + requested_output <= decode_cap on BOTH estimated and exact paths.
        CHECK(!select_route(sig, std::nullopt, {c9}, dev, settings).ok);
        c9.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, offered_output_tokens({2014, 4, 4, 2048, 2047, true}), ""};
        CHECK(!select_route(sig, std::nullopt, {c9}, dev, settings).ok);
        // Strict corelib ("core") enforces output budget too; explicit fit.enforces_output_budget overrides backend default.
        auto c_core = make_candidate("qwen4-core:35b-a3b", "npu", "35B", false, false, true, true, 2048, true, true, false);
        c_core.backend = "core";
        c_core.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, 33, ""};
        CHECK(!select_route(sig, std::nullopt, {c_core}, dev, settings).ok);
        auto c_ext = make_candidate("ext:4b", "npu", "4B", false, false, true, true, 2048, true, true, false);
        c_ext.backend = "custom-ext";
        c_ext.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2014, 33, "", true};
        CHECK(!select_route(sig, std::nullopt, {c_ext}, dev, settings).ok);
        c_ext.context_fit->enforces_output_budget = false;
        CHECK(select_route(sig, std::nullopt, {c_ext}, dev, settings).ok);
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

        // With max_tokens=8: NPU offers 12 >= 8 (fits), GPU offers 3 < 8 (excluded before ranking).
        RequestSignals with_budget = no_budget;
        with_budget.requested_output_tokens = 8;
        DeviceState busy_npu = dev;
        busy_npu.npu_busy = true;
        const auto npu_only = select_route(with_budget, DecisionAnswer{Difficulty::Hard, 0.9, false, 0.1}, {c4, c9}, busy_npu, settings);
        CHECK(npu_only.ok && npu_only.model == "qwen3.5:4b" && npu_only.rule == "single-candidate");
        CHECK(npu_only.evaluations.size() == 2 && npu_only.evaluations[0].eligible && !npu_only.evaluations[1].eligible);
        CHECK(npu_only.evaluations[1].rejected_reason == "missing:context_length");

        // With max_tokens=13: OGA GPU is excluded (3 < 13 -> 400 on named GPU Chat),
        // while native NPU caps output at offered=12 (200 finish_reason="length" on named NPU Chat) -> selects NPU.
        RequestSignals too_much_out = no_budget;
        too_much_out.requested_output_tokens = 13;
        const auto npu_capped = select_route(too_much_out, std::nullopt, {c4, c9}, dev, settings);
        CHECK(npu_capped.ok && npu_capped.model == "qwen3.5:4b" && npu_capped.rule == "single-candidate");
        CHECK(npu_capped.evaluations[0].eligible && npu_capped.evaluations[0].max_output_tokens == 12);
        CHECK(!npu_capped.evaluations[1].eligible && npu_capped.evaluations[1].rejected_reason == "missing:context_length");
        // When NPU prompt leaves 0 output tokens too (offered=0), neither fits -> 404.
        auto c4_full = c4;
        c4_full.context_fit = CandidateContextFit{ContextCheckSource::Exact, 2048, offered_output_tokens({2048, 4, 4, 2048, 2048, false}), ""};
        CHECK(!select_route(too_much_out, std::nullopt, {c4_full, c9}, dev, settings).ok);
        // Request-wide complexity estimate remains distinct from per-candidate exact count:
        // rules-only threshold uses signals.estimated_prompt_tokens (300 < 512 -> easy/warm-default),
        // even when exact rendered tokens exceed 512 on both candidates.
        auto c4_med = c4;
        auto c9_med = c9;
        c4_med.context_fit = CandidateContextFit{ContextCheckSource::Exact, 900, 1148, ""};
        c9_med.context_fit = CandidateContextFit{ContextCheckSource::Exact, 908, 1139, ""};
        const auto rules_sep = select_route(no_budget, std::nullopt, {c4_med, c9_med}, dev, settings, "no_decision_model");
        CHECK(rules_sep.ok && rules_sep.model == "qwen3.5:4b" && rules_sep.rule == "rules-only");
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

        // 6a. Warm NPU ("flm", ctx=2048) + Cold GPU ("oga-hipep", ctx=2048):
        //     Warm NPU stays eligible (caps at 1548); Cold GPU is excluded (500 + 4096 > 2048). No eviction!
        auto warm_npu = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, true, true);
        auto cold_gpu = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, false, false);
        warm_npu.context_fit = CandidateContextFit{ContextCheckSource::Exact, 500, 1548, "", false};
        cold_gpu.context_fit = CandidateContextFit{ContextCheckSource::Estimated, 500, std::nullopt, ""};
        DeviceState npu_only;
        npu_only.warm_npu_tag = "qwen3.5:4b";
        npu_only.default_tag = "qwen3.5:4b";
        const auto r_keep_npu = select_route(big_out, std::nullopt, {warm_npu, cold_gpu}, npu_only, settings);
        CHECK(r_keep_npu.ok && r_keep_npu.model == "qwen3.5:4b" && r_keep_npu.rule == "single-candidate");
        CHECK(r_keep_npu.evaluations[0].eligible && r_keep_npu.evaluations[0].max_output_tokens == 1548);
        CHECK(!r_keep_npu.evaluations[1].eligible && r_keep_npu.evaluations[1].context_source == ContextCheckSource::Estimated);
        CHECK(r_keep_npu.evaluations[1].rejected_reason == "missing:context_length");

        // 6b. Warm GPU ("oga-hipep", ctx=2048) + Cold NPU ("flm", ctx=2048):
        //     Turn 1 picks Cold NPU; Turn 2 (now NPU is Warm, GPU is Cold) STILL picks NPU -> zero ping-pong!
        auto cold_npu = make_candidate("qwen3.5:4b", "npu", "4B", true, false, true, true, 2048, true, false, false);
        auto warm_gpu = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 2048, true, true, true);
        cold_npu.context_fit = CandidateContextFit{ContextCheckSource::Estimated, 500, std::nullopt, ""};
        warm_gpu.context_fit = CandidateContextFit{ContextCheckSource::Exact, 500, 1547, "", true};
        DeviceState gpu_only;
        gpu_only.warm_gpu_tag = "qwen3.5-oga-hipep:9b";
        gpu_only.default_tag = "qwen3.5-oga-hipep:9b";
        const auto r_turn1 = select_route(big_out, std::nullopt, {cold_npu, warm_gpu}, gpu_only, settings);
        CHECK(r_turn1.ok && r_turn1.model == "qwen3.5:4b" && r_turn1.rule == "single-candidate");
        const auto r_turn2 = select_route(big_out, std::nullopt, {warm_npu, cold_gpu}, npu_only, settings);
        CHECK(r_turn2.ok && r_turn2.model == "qwen3.5:4b" && r_turn2.rule == "single-candidate");

        // 6c. Two strict OGA GPUs at ctx=2048 (one warm, one cold): BOTH excluded -> 404, no ping-pong,
        //     and 404 diagnostic mentions requested output tokens rather than only "500 estimated tokens".
        auto cold_gpu2 = make_candidate("qwen3.5-oga-hipep:4b", "gpu", "4B", true, false, true, true, 2048, true, false, false);
        cold_gpu2.context_fit = CandidateContextFit{ContextCheckSource::Estimated, 500, std::nullopt, ""};
        const auto r_both_gpu = select_route(big_out, std::nullopt, {warm_gpu, cold_gpu2}, gpu_only, settings);
        CHECK(!r_both_gpu.ok);
        CHECK(r_both_gpu.error_message.find("4096 requested output tokens") != std::string::npos);

        // 6d. Cold strict OGA GPU with larger context (8192) still passes (500 + 4096 <= 8192).
        auto cold_gpu_big = make_candidate("qwen3.5-oga-hipep:9b", "gpu", "9B", true, false, true, true, 8192, true, false, false);
        const auto r_big_ctx = select_route(big_out, std::nullopt, {warm_gpu, cold_gpu_big}, gpu_only, settings);
        CHECK(r_big_ctx.ok && r_big_ctx.model == "qwen3.5-oga-hipep:9b");

        // 6e. Overflow-safety: huge requested_output_tokens does not overflow signed arithmetic.
        RequestSignals huge_out;
        huge_out.estimated_prompt_tokens = 500;
        huge_out.requested_output_tokens = std::numeric_limits<long long>::max();
        CHECK(!select_route(huge_out, std::nullopt, {cold_gpu_big}, {}, settings).ok);

        // 6f. Strict estimated decode-cap boundary (W57-1): oga-hipep/core cap is context_length - 1 (2047 at ctx=2048),
        //     matching exact offered_output_tokens so a 1-token boundary request cannot ping-pong warm<->cold.
        auto cold_gpu_plain = make_candidate("qwen3.5-oga-hipep:4b", "gpu", "4B", true, false, true, true, 2048, true, false, false);
        RequestSignals cap_ok{.estimated_prompt_tokens = 500, .requested_output_tokens = 1547};
        RequestSignals cap_over{.estimated_prompt_tokens = 500, .requested_output_tokens = 1548};
        CHECK(select_route(cap_ok, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
        CHECK(!select_route(cap_over, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
        RequestSignals prompt_at_2046{.estimated_prompt_tokens = 2046};
        RequestSignals prompt_at_2047{.estimated_prompt_tokens = 2047};
        CHECK(select_route(prompt_at_2046, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
        CHECK(!select_route(prompt_at_2047, std::nullopt, {cold_gpu_plain}, {}, settings).ok);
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
    test_wp57_per_candidate_context_fit();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS all auto_route tests\n");
    return 0;
}
