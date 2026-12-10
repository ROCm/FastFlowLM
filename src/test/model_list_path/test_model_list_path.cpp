/// \file test_model_list_path.cpp
/// \brief find_model_list honours FLM_CONFIG_PATH, and says so on stderr only
///        when asked to.
/// \note  `flm list --json` and `flm validate --json` must print exactly one
///        JSON document; a caller that reads them with stderr merged into
///        stdout cannot parse an informational line ahead of the JSON.
///        POSIX only (setenv); CI runs it on Linux.
#include "utils/utils.hpp"
#include "../phi4_core/test_support.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

namespace {
namespace fs = std::filesystem;

void SetConfigPath(const std::string& value) {
    setenv("FLM_CONFIG_PATH", value.c_str(), 1);
}

/// \brief a model_list.json named by FLM_CONFIG_PATH for the length of a test
struct ConfigOverride {
    fs::path catalog;
    ConfigOverride() {
        catalog = fs::temp_directory_path() /
                  ("flm-model-list-path-" + std::to_string(std::random_device{}()) + ".json");
        std::ofstream(catalog) << R"({"model_path": "models", "models": {}})";
        SetConfigPath(catalog.string());
    }
    ~ConfigOverride() {
        SetConfigPath("");
        std::error_code ignored;
        fs::remove(catalog, ignored);
    }
};

/// \brief run find_model_list with stdout and stderr captured
/// \return the path it found, and everything it printed
std::pair<std::string, std::string> FindCapturing(bool quiet) {
    std::ostringstream sink;
    auto* previous_out = std::cout.rdbuf(sink.rdbuf());
    auto* previous_err = std::cerr.rdbuf(sink.rdbuf());
    std::string path;
    try {
        path = utils::find_model_list(quiet);
    } catch (...) {
        std::cout.rdbuf(previous_out);
        std::cerr.rdbuf(previous_err);
        throw;
    }
    std::cout.rdbuf(previous_out);
    std::cerr.rdbuf(previous_err);
    return {path, sink.str()};
}

void TestOverrideIsAnnouncedByDefault() {
    ConfigOverride config;
    const auto [path, printed] = FindCapturing(false);
    TEST_REQUIRE(path == config.catalog.string());
    RequireContains(printed, "Using custom model list path");
}

void TestQuietOverridePrintsNothing() {
    ConfigOverride config;
    const auto [path, printed] = FindCapturing(true);
    TEST_REQUIRE(path == config.catalog.string());
    TEST_REQUIRE(printed.empty());
}

}  // namespace

int main() {
    RunTest(TestOverrideIsAnnouncedByDefault, "TestOverrideIsAnnouncedByDefault");
    RunTest(TestQuietOverridePrintsNothing, "TestQuietOverridePrintsNothing");
    return 0;
}
