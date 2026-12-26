/// \file test_dual_serve.cpp
/// \brief `flm serve <model> <second_model>`: which pairs of the shipped catalog may start, and what the others are told
/// \note No NPU, GPU or engine library: the backends are registered without a working factory, and nothing is loaded.
#include "AutoModel/model_backend.hpp"  // first: MSVC would find the real device_runtime.hpp beside dual_serve.hpp
#include "dual_serve.hpp"
#include "../phi4_core/test_support.hpp"

#include <cstdlib>
#include <functional>
#include <string>
#include <utility>

namespace flm::backend {
// The families and backends of the tags below, as the Windows release build registers them.
void register_builtin_backends(BackendRegistry& registry) {
    const auto factory = [](const BackendContext&) { return std::unique_ptr<ModelBackend>(); };
    for (const char* family : {"qwen3.5", "gemma3", "gemma3-text", "llama3"})
        registry.register_backend(family, kFlmBackendId, factory);
    for (const char* family : {"qwen3.5", "gemma3", "qwen2"})
        registry.register_backend(family, kOgaHipepBackendId, factory);
}
}  // namespace flm::backend

namespace {

constexpr const char* kNpu = "qwen3.5:4b";
constexpr const char* kGpu = "qwen3.5-oga-hipep:9b";
using Tags = std::pair<std::string, std::string>;
using Change = std::function<void(program_args_t&)>;

/// \brief run the check as `flm serve <first> <second>` does, with the options `change` sets
Tags check(const std::string& first, const std::string& second, const Change& change = {},
           const std::string& frontend = "builtin") {
    static model_list models = [] {
        std::string path = FLM_TEST_MODEL_LIST_PATH, directory = ".";
        return model_list(path, directory, "aie2p", {"flm", "oga-hipep"});
    }();
    program_args_t args;
    args.model_tag = first;
    args.second_model_tag = second;
    args.max_loaded_models = 2;
    if (change) change(args);
    return flm::residency::validate_dual_serve_models(models, args, [&](const nlohmann::json&) { return frontend; });
}

void refused(const std::string& first, const std::string& second, const char* reason, const Change& change = {},
             const std::string& frontend = "builtin") {
    RequireContains(RequireThrows([&] { check(first, second, change, frontend); }), reason);
}

void test_both_measured_pairs_start_in_either_order() {
    TEST_REQUIRE(check(kNpu, kGpu) == Tags(kNpu, kGpu));
    TEST_REQUIRE(check(kGpu, kNpu) == Tags(kGpu, kNpu));
    TEST_REQUIRE(check("gemma3:4b", "gemma3-oga-hipep:4b") == Tags("gemma3:4b", "gemma3-oga-hipep:4b"));
    // A client's prefix and a bare family (its first size) name the same models.
    TEST_REQUIRE(check("gemma3-oga-hipep", "Ollama/gemma3:4b") == Tags("gemma3-oga-hipep:4b", "gemma3:4b"));
}

void test_context_is_held_to_both_defaults() {
    const auto ctx = [](int tokens) { return [tokens](program_args_t& args) { args.ctx_length = tokens; }; };
    check(kNpu, kGpu, ctx(8192));
    check(kNpu, kGpu, ctx(100));  // raised to 512, as the server does
    check("gemma3:4b", "gemma3-oga-hipep:4b", ctx(32768));  // the defaults are 65536 and 32768
    refused("gemma3:4b", "gemma3-oga-hipep:4b", "gemma3-oga-hipep:4b: --ctx-len 65536 is above its default of 32768", ctx(65536));
    refused(kGpu, kNpu, "--ctx-len 32769", ctx(32769));
}

void test_only_two_different_chat_models() {
    refused("qwen3.5:4bb", kGpu, "unknown model 'qwen3.5:4bb'");
    refused(kNpu, "no-such-model", "unknown model 'no-such-model'");
    refused(kNpu, "Ollama/", "unknown model 'Ollama/'");
    for (const char* tag : {"embed-gemma:300m", "whisper-v3:turbo", "qwen3-tts:1.7b-customvoice", "d3:mini", "r2t2:1.7b"}) {
        refused(tag, kGpu, "is not a chat model");
        refused(kGpu, tag, "is not a chat model");
    }
    refused(kNpu, kNpu, "twice");
    refused("Ollama/qwen3.5:4b", kNpu, "twice");
    refused("qwen3.5", "qwen3.5:0.8b", "twice");
}

void test_one_model_for_each_device() {
    refused(kNpu, "gemma3:4b", "qwen3.5:4b runs on the npu and gemma3:4b on the npu");
    refused(kGpu, "gemma3-oga-hipep:4b", "on the gpu");
    // --backend and FLM_BACKEND move both models, so neither leaves one for each device.
    refused(kNpu, kGpu, "qwen3.5-oga-hipep:9b on the npu", [](program_args_t& args) { args.backend = "flm"; });
    refused(kNpu, kGpu, "Backend 'core'", [](program_args_t& args) { args.backend = "core"; });
#ifdef _WIN32
    _putenv_s("FLM_BACKEND", "oga-hipep");
    refused(kNpu, kGpu, "qwen3.5:4b runs on the gpu");
    _putenv_s("FLM_BACKEND", "");
#else
    setenv("FLM_BACKEND", "oga-hipep", 1);
    refused(kNpu, kGpu, "qwen3.5:4b runs on the gpu");
    unsetenv("FLM_BACKEND");
#endif
    check(kNpu, kGpu);
}

void test_only_measured_models_and_settings() {
    refused("llama3.2:1b", kGpu, "llama3.2:1b: its memory use next to another model has not been measured");
    refused(kNpu, "qwen2.5-it-oga-hipep:14b", "qwen2.5-it-oga-hipep:14b: its memory use");
    refused("gemma3:4b", kGpu, "have not been measured together");
    refused(kNpu, "gemma3-oga-hipep:4b", "have not been measured together");
    for (const auto& [flag, member] : {std::pair{"--prefix-slots", &program_args_t::prefix_slots},
                                       {"--prefix-cache-mb", &program_args_t::prefix_cache_mb},
                                       {"--prefix-min-gain", &program_args_t::prefix_min_gain},
                                       {"--prefix-min-boundary", &program_args_t::prefix_min_boundary},
                                       {"--prefill-chunk-len", &program_args_t::prefill_chunk_len}})
        refused(kNpu, kGpu, flag, [member = member](program_args_t& args) { args.*member = 4; });
    refused(kNpu, kGpu, "its memory use", {}, "an-extension");
}

// A catalog entry's own limits count like the flags: prefix_slots was not measured, a lower context cap needs less.
void test_catalog_limits_and_the_measured_peak() {
    nlohmann::json info = {{"default_context_length", 32768}, {"residency_peak_mib", {{"flm", 10240u}}}};
    program_args_t args;
    args.max_loaded_models = 2;
    const auto peak = [&](int ctx_length = -1) {
        return flm::residency::calibrated_peak_mib(info, flm::backend::resolve_model_backend({{"details", {{"family", "qwen3.5"}}}}, "flm"),
                                                   "builtin", flm::residency::requested_settings(args), ctx_length);
    };
    TEST_REQUIRE(peak() == 10240 && peak(65536) == 0);
    info["max_context_length"] = 8192;
    TEST_REQUIRE(peak() == 10240 && peak(65536) == 10240);  // capped to 8192
    info["prefix_slots"] = 0;
    TEST_REQUIRE(peak() == 0);
}

}  // namespace

int main() {
    RunTest(test_both_measured_pairs_start_in_either_order, "both measured pairs start, in either order");
    RunTest(test_context_is_held_to_both_defaults, "--ctx-len is held to both models' defaults");
    RunTest(test_only_two_different_chat_models, "only two different chat models of the catalog");
    RunTest(test_one_model_for_each_device, "one model for the NPU and one for the GPU");
    RunTest(test_only_measured_models_and_settings, "only models and settings whose memory use was measured");
    RunTest(test_catalog_limits_and_the_measured_peak, "a catalog entry's own limits and the measured memory use");
    return FailureCount() ? 1 : 0;
}
