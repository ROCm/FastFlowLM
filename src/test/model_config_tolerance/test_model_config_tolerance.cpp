/// \file test_model_config_tolerance.cpp
/// \brief An empty or corrupt model config.json makes that one model read as
///        needing a re-pull; it does not fail the status check of every model.
/// \note  Older FLM releases could leave an empty config.json behind after an
///        interrupted download, and `flm list` then failed outright.
#include "model_downloader.hpp"
#include "../phi4_core/test_support.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>

namespace {
namespace fs = std::filesystem;
using Status = ModelDownloader::ModelStatus;

void Write(const fs::path& path, std::string_view bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    TEST_REQUIRE(stream.good());
}

/// \brief a catalog of two models, "good" installed and "broken" whose config
///        is written by each test
struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("flm-model-config-tolerance-" + std::to_string(std::random_device{}()));
    fs::path broken_config = root / "models" / "broken-model" / "config.json";
    std::string catalog_path;
    std::string root_string;

    Fixture() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
        const auto entry = [](const char* name) {
            return nlohmann::json{{"1b", {
                {"name", name}, {"url", "https://example.invalid/repo"},
                {"file_url", "https://example.invalid/api"}, {"flm_min_version", "1.0.3"},
                {"files", {"config.json", "model.bin"}}}}};
        };
        const nlohmann::json catalog = {
            {"model_path", "models"},
            {"models", {{"good-model", entry("good-model")}, {"broken-model", entry("broken-model")}}}};
        // Records that match no local file, so verification removes the config.
        const nlohmann::json records = {
            {{"path", "config.json"}, {"size", 23}, {"oid", std::string(40, '0')}},
            {{"path", "model.bin"}, {"size", 8}, {"oid", std::string(40, '0')}}};
        const nlohmann::json info = {{"good-model:1b", records}, {"broken-model:1b", records}};
        catalog_path = (root / "model_list.json").string();
        root_string = root.string();
        Write(catalog_path, catalog.dump());
        Write(root / "model_info.json", info.dump());
#ifdef _WIN32
        _putenv_s("FLM_MODELINFO_PATH", (root / "model_info.json").string().c_str());
#else
        setenv("FLM_MODELINFO_PATH", (root / "model_info.json").string().c_str(), 1);
#endif
        Write(root / "models" / "good-model" / "config.json", R"({"flm_version":"1.0.3"})");
        Write(root / "models" / "good-model" / "model.bin", "weights!");
        Write(broken_config.parent_path() / "model.bin", "weights!");
    }
    ~Fixture() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
};

/// \brief status of both models under a fast check, with what went to each stream
struct Observed {
    Status good;
    Status broken;
    std::string out;
    std::string err;
};

Observed FastCheck(const Fixture& fixture, bool sub_process_mode) {
    std::string catalog_path = fixture.catalog_path, root = fixture.root_string;
    model_list models(catalog_path, root);
    ModelDownloader downloader(models);
    std::ostringstream out, err;
    auto* previous_out = std::cout.rdbuf(out.rdbuf());
    auto* previous_err = std::cerr.rdbuf(err.rdbuf());
    Observed observed{};
    try {
        // A fast check, as `flm list` (sub-process mode with --json) and `flm run` ask.
        observed.good = downloader.is_model_downloaded("good-model:1b", sub_process_mode, true);
        observed.broken = downloader.is_model_downloaded("broken-model:1b", sub_process_mode, true);
    } catch (...) {
        std::cout.rdbuf(previous_out);
        std::cerr.rdbuf(previous_err);
        throw;
    }
    std::cout.rdbuf(previous_out);
    std::cerr.rdbuf(previous_err);
    observed.out = out.str();
    observed.err = err.str();
    return observed;
}

void RequireBrokenNeedsRepull(std::string_view config_bytes) {
    Fixture fixture;
    Write(fixture.broken_config, config_bytes);
    // `flm list --json`: both streams stay clean, since Lemonade on Windows
    // merges stderr into the stdout it parses as JSON.
    const auto quiet = FastCheck(fixture, true);
    TEST_REQUIRE(quiet.good == Status::Ready);
    TEST_REQUIRE(quiet.broken == Status::Outdated);
    TEST_REQUIRE(quiet.out.empty());
    TEST_REQUIRE(quiet.err.empty());
    // Interactive callers are told which file to repair, on stderr only.
    const auto interactive = FastCheck(fixture, false);
    TEST_REQUIRE(interactive.good == Status::Ready);
    TEST_REQUIRE(interactive.broken == Status::Outdated);
    TEST_REQUIRE(interactive.out.find("config") == std::string::npos);
    RequireContains(interactive.err, fixture.broken_config.string());
}

void TestEmptyConfigNeedsRepull() { RequireBrokenNeedsRepull(""); }

void TestGarbageConfigNeedsRepull() { RequireBrokenNeedsRepull("{\"flm_version\": \"1.0"); }

void TestNonObjectConfigNeedsRepull() { RequireBrokenNeedsRepull("[1, 2, 3]"); }

void TestNonStringVersionIsOutdated() {
    Fixture fixture;
    Write(fixture.broken_config, R"({"flm_version": 103})");
    const auto observed = FastCheck(fixture, true);
    TEST_REQUIRE(observed.good == Status::Ready);
    TEST_REQUIRE(observed.broken == Status::Outdated);
}

void TestFullCheckRemovesCorruptConfigSoPullRefetchesIt() {
    // A pull checks the outdated model in full first (own_model_status), which
    // deletes the corrupt config; the file is then missing and downloaded again
    // without --force.
    Fixture fixture;
    Write(fixture.broken_config, "");
    std::string catalog_path = fixture.catalog_path, root = fixture.root_string;
    model_list models(catalog_path, root);
    ModelDownloader downloader(models);
    std::ostringstream sink;
    auto* previous_out = std::cout.rdbuf(sink.rdbuf());
    auto* previous_err = std::cerr.rdbuf(sink.rdbuf());
    Status full = Status::Ready, after = Status::Ready;
    try {
        full = downloader.is_model_downloaded("broken-model:1b", true, false);
        after = downloader.is_model_downloaded("broken-model:1b", true, true);
    } catch (...) {
        std::cout.rdbuf(previous_out);
        std::cerr.rdbuf(previous_err);
        throw;
    }
    std::cout.rdbuf(previous_out);
    std::cerr.rdbuf(previous_err);
    TEST_REQUIRE(full == Status::Outdated);
    TEST_REQUIRE(!fs::exists(fixture.broken_config));
    TEST_REQUIRE(after == Status::Missing);
}

}  // namespace

int main() {
    RunTest(TestEmptyConfigNeedsRepull, "TestEmptyConfigNeedsRepull");
    RunTest(TestGarbageConfigNeedsRepull, "TestGarbageConfigNeedsRepull");
    RunTest(TestNonObjectConfigNeedsRepull, "TestNonObjectConfigNeedsRepull");
    RunTest(TestNonStringVersionIsOutdated, "TestNonStringVersionIsOutdated");
    RunTest(TestFullCheckRemovesCorruptConfigSoPullRefetchesIt,
            "TestFullCheckRemovesCorruptConfigSoPullRefetchesIt");
    return 0;
}
