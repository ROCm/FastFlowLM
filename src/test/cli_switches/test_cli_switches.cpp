/// \file test_cli_switches.cpp
/// \brief --think and --tools on the command line: the value parser, and what parse_options accepts and refuses
/// \note parse_options needs Boost program_options, so this test builds only where Boost is installed (CI installs it).
#include "program_args.hpp"
#include "utils/vm_args.hpp"
#include "../phi4_core/test_support.hpp"

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace {

/// \brief run parse_options on these words, as if typed on the command line (the first word is the program name)
bool parse(std::initializer_list<const char*> words, program_args_t& out) {
    std::vector<std::string> storage(words.begin(), words.end());
    std::vector<char*> argv;
    for (auto& word : storage) argv.push_back(word.data());
    argv.push_back(nullptr);
    return arg_utils::parse_options(static_cast<int>(storage.size()), argv.data(), out);
}

void test_on_off_values_are_read_case_insensitively() {
    for (const char* text : {"on", "ON", "On", "true", "TRUE", "1"}) {
        std::optional<bool> value;
        TEST_REQUIRE(parse_on_off(text, value));
        TEST_REQUIRE(value == std::optional<bool>(true));
    }
    for (const char* text : {"off", "OFF", "false", "False", "0"}) {
        std::optional<bool> value;
        TEST_REQUIRE(parse_on_off(text, value));
        TEST_REQUIRE(value == std::optional<bool>(false));
    }
}

void test_other_values_are_refused() {
    for (const char* text : {"", "yes", "no", "2", "onn", " on"}) {
        std::optional<bool> value;
        TEST_REQUIRE(!parse_on_off(text, value));
        TEST_REQUIRE(!value.has_value());
    }
}

void test_think_without_model_dir_is_refused() {
    program_args_t args;
    TEST_REQUIRE(!parse({"flm", "run", "--think", "on"}, args));
    TEST_REQUIRE(!args.think_override.has_value());
}

void test_tools_without_model_dir_is_refused() {
    program_args_t args;
    TEST_REQUIRE(!parse({"flm", "run", "qwen3:1.7b", "--tools", "off"}, args));
    TEST_REQUIRE(!args.tools_override.has_value());
}

void test_a_value_other_than_on_or_off_is_refused() {
    program_args_t args;
    TEST_REQUIRE(!parse({"flm", "run", "--model-dir", "./pkg", "--family", "qwen3", "--think", "maybe"}, args));
    TEST_REQUIRE(!args.think_override.has_value());
}

void test_on_and_off_are_taken_into_the_overrides() {
    program_args_t args;
    TEST_REQUIRE(parse({"flm", "run", "--model-dir", "./pkg", "--family", "qwen3", "--think", "on", "--tools", "off"},
                       args));
    TEST_REQUIRE(args.think_override == std::optional<bool>(true));
    TEST_REQUIRE(args.tools_override == std::optional<bool>(false));
}

void test_without_the_flags_the_template_decides() {
    program_args_t args;
    TEST_REQUIRE(parse({"flm", "run", "--model-dir", "./pkg", "--family", "qwen3"}, args));
    TEST_REQUIRE(!args.think_override.has_value());
    TEST_REQUIRE(!args.tools_override.has_value());
}

void test_auto_model_flags() {
    // Default off; --decision alone never enables routing.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--decision", "d3:mini"}, args));
        TEST_REQUIRE(!args.auto_model);
        TEST_REQUIRE(args.auto_models.empty());
    }
    // Serve with --auto-model and optional --auto-models.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--auto-model"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.auto_models.empty());
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--auto-model", "--auto-models", "qwen3.5:4b,qwen3.5-oga-hipep:9b"}, args));
        TEST_REQUIRE(args.auto_model);
        TEST_REQUIRE(args.auto_models == "qwen3.5:4b,qwen3.5-oga-hipep:9b");
    }
    // --auto-models without --auto-model is refused.
    {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "--auto-models", "qwen3.5:4b"}, args));
    }
    // Non-serve commands refuse --auto-model and --auto-models (including early-return commands).
    for (const char* cmd : {"run", "bench", "list", "pull", "validate", "version"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", cmd, "--auto-model"}, args));
        program_args_t args2;
        TEST_REQUIRE(!parse({"flm", cmd, "--auto-model", "--auto-models", "qwen3.5:4b"}, args2));
    }
    // --help keeps precedence; --version with --auto-model is refused.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "--auto-model", "--help"}, args));
        TEST_REQUIRE(args.command == "help");
    }
    {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "--auto-model", "--version"}, args));
    }
    // Empty list, empty elements, and recursive 'auto' alias are refused.
    for (const char* bad : {"", "   ", ",qwen3.5:4b", "qwen3.5:4b,", "qwen3.5:4b,,llama3.2:1b", "auto", "qwen3.5:4b,auto"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "--auto-model", "--auto-models", bad}, args));
    }
}

void test_lora_flags_and_resident_config() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "flm_test_cli_lora";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / "adapter_a");
    fs::create_directories(tmp / "adapter_b");
    fs::create_directories(tmp / "adapter_c");
    const fs::path regular_file = tmp / "not_a_dir.txt";
    {
        std::ofstream(regular_file) << "x";
    }

    auto write_json = [&](const std::string& name, const nlohmann::json& j) {
        const fs::path p = tmp / name;
        std::ofstream(p) << j.dump(2);
        return p.string();
    };

    const std::string dir_a = (tmp / "adapter_a").string();
    const std::string valid_cfg = write_json("valid.json", {
        {"max_resident_mb", 1024},
        {"default", nullptr},
        {"adapters", {
            {{"id", "a"}, {"path", "adapter_a"}},
            {{"id", "b"}, {"path", "adapter_b"}},
            {{"id", "c"}, {"path", "adapter_c"}},
        }}
    });

    // Valid --lora-adapter on run and serve.
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "run", "gemma4e-flash:e4b", "--lora-adapter", dir_a.c_str()}, args));
        TEST_REQUIRE(args.lora_adapter_path == dir_a);
    }
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "gemma4e-flash:e4b", "--lora-adapter", dir_a.c_str()}, args));
        TEST_REQUIRE(args.lora_adapter_path == dir_a);
    }
    // Missing path or non-directory rejected.
    {
        program_args_t args;
        const std::string missing = (tmp / "does_not_exist").string();
        TEST_REQUIRE(!parse({"flm", "run", "gemma4e-flash:e4b", "--lora-adapter", missing.c_str()}, args));
    }
    {
        program_args_t args;
        const std::string file_str = regular_file.string();
        TEST_REQUIRE(!parse({"flm", "run", "gemma4e-flash:e4b", "--lora-adapter", file_str.c_str()}, args));
    }
    // Non-run/serve commands refuse --lora-adapter.
    for (const char* cmd : {"list", "pull", "bench", "validate", "version"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", cmd, "--lora-adapter", dir_a.c_str()}, args));
    }

    // Valid --lora-adapters (3 adapters, relative paths, default: null, custom max_resident_mb).
    {
        program_args_t args;
        TEST_REQUIRE(parse({"flm", "serve", "gemma4e-flash:e4b", "--lora-adapters", valid_cfg.c_str()}, args));
        const auto parsed = read_resident_lora_config(valid_cfg);
        TEST_REQUIRE(parsed.adapters.size() == 3);
        TEST_REQUIRE(parsed.default_id.empty());
        TEST_REQUIRE(parsed.max_resident_mb == 1024);
        TEST_REQUIRE(parsed.adapters[0].first == "a");
        TEST_REQUIRE(fs::path(parsed.adapters[0].second) == (tmp / "adapter_a").lexically_normal());
    }
    // Omitting default selects the first adapter; max_resident_mb uses default.
    {
        const std::string def_cfg = write_json("def.json", {
            {"adapters", {{{"id", "first"}, {"path", "adapter_a"}}}}
        });
        const auto parsed = read_resident_lora_config(def_cfg);
        TEST_REQUIRE(parsed.default_id == "first");
        TEST_REQUIRE(parsed.max_resident_mb == kDefaultMaxResidentLoraMb);
    }
    // Up to kMaxResidentLoraAdapters (16) accepted; 17 rejected.
    {
        nlohmann::json list16 = nlohmann::json::array();
        for (std::size_t i = 0; i < kMaxResidentLoraAdapters; ++i) {
            list16.push_back({{"id", "a" + std::to_string(i)}, {"path", "adapter_a"}});
        }
        const std::string cfg16 = write_json("cfg16.json", {{"adapters", list16}});
        TEST_REQUIRE(read_resident_lora_config(cfg16).adapters.size() == kMaxResidentLoraAdapters);

        list16.push_back({{"id", "overflow"}, {"path", "adapter_a"}});
        const std::string cfg17 = write_json("cfg17.json", {{"adapters", list16}});
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "gemma4e-flash:e4b", "--lora-adapters", cfg17.c_str()}, args));
    }
    // Mutual exclusion and serve-only restriction.
    {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "gemma4e-flash:e4b",
                             "--lora-adapter", dir_a.c_str(),
                             "--lora-adapters", valid_cfg.c_str()}, args));
    }
    for (const char* cmd : {"run", "list", "pull", "bench", "validate", "version"}) {
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", cmd, "--lora-adapters", valid_cfg.c_str()}, args));
    }
    // Malformed configs rejected: empty adapters, duplicate IDs, unknown default, non-positive max_resident_mb.
    const std::vector<nlohmann::json> bad_configs = {
        {{"adapters", nlohmann::json::array()}},
        {{"adapters", {{{"id", "dup"}, {"path", "adapter_a"}}, {{"id", "dup"}, {"path", "adapter_b"}}}}},
        {{"adapters", {{{"id", ""}, {"path", "adapter_a"}}}}},
        {{"default", "missing"}, {"adapters", {{{"id", "a"}, {"path", "adapter_a"}}}}},
        {{"default", ""}, {"adapters", {{{"id", "a"}, {"path", "adapter_a"}}}}},
        {{"max_resident_mb", 0}, {"adapters", {{{"id", "a"}, {"path", "adapter_a"}}}}},
        {{"max_resident_mb", -128}, {"adapters", {{{"id", "a"}, {"path", "adapter_a"}}}}},
        {{"adapters", {{{"id", "a"}, {"path", "missing_sub_dir"}}}}},
    };
    for (std::size_t i = 0; i < bad_configs.size(); ++i) {
        const std::string bad_path = write_json("bad_" + std::to_string(i) + ".json", bad_configs[i]);
        program_args_t args;
        TEST_REQUIRE(!parse({"flm", "serve", "gemma4e-flash:e4b", "--lora-adapters", bad_path.c_str()}, args));
    }

    fs::remove_all(tmp, ec);
}

}  // namespace

int main() {
    RunTest(test_on_off_values_are_read_case_insensitively, "on/off values are read case-insensitively");
    RunTest(test_other_values_are_refused, "other values are refused");
    RunTest(test_think_without_model_dir_is_refused, "--think without --model-dir is refused");
    RunTest(test_tools_without_model_dir_is_refused, "--tools without --model-dir is refused");
    RunTest(test_a_value_other_than_on_or_off_is_refused, "--think with a value other than on/off is refused");
    RunTest(test_on_and_off_are_taken_into_the_overrides, "--think on and --tools off become the overrides");
    RunTest(test_without_the_flags_the_template_decides, "without the flags the template decides");
    RunTest(test_auto_model_flags, "--auto-model and --auto-models parse and validation");
    RunTest(test_lora_flags_and_resident_config, "--lora-adapter and --lora-adapters parse and validation");
    if (FailureCount() > 0) return 1;
    std::cout << "PASS all cli switch tests\n";
    return 0;
}
