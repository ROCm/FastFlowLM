/// \file test_cli_switches.cpp
/// \brief --think and --tools on the command line: the value parser, and what parse_options accepts and refuses
/// \note parse_options needs Boost program_options, so this test builds only where Boost is installed (CI installs it).
#include "program_args.hpp"
#include "utils/vm_args.hpp"
#include "../phi4_core/test_support.hpp"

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
    if (FailureCount() > 0) return 1;
    std::cout << "PASS all cli switch tests\n";
    return 0;
}
