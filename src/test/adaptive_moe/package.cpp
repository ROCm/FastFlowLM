/// \file package.cpp
/// \brief Local package identity must not depend on which execution providers are linked.
#include "AutoModel/local_model_adaptive.hpp"
#include "AutoModel/local_model_oga.hpp"
#include "AutoModel/local_model_npu.hpp"
#include "../phi4_core/test_support.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
namespace fs = std::filesystem;

struct Folder {
    const fs::path path = fs::temp_directory_path() /
        ("flm-adaptive-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    Folder() { TEST_REQUIRE(fs::create_directory(path)); }
    ~Folder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }

    void put(const char* name, const char* contents = "{}") const {
        std::ofstream out(path / name);
        out << contents;
        out.close();
        TEST_REQUIRE(out.good());
    }

    auto inspect() const {
        return flm::catalog::build_local_model_entry(path, "qwen4", "aie2p");
    }
};

void disabled_provider() {
    Folder folder;
    folder.put("adaptive_moe.json");
    const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
    RequireContains(error, "adaptive_moe.json");
    RequireContains(error, "not supported");
}

void mixed(const char* marker, const char* backend) {
    Folder folder;
    folder.put("config.json");
    folder.put("tokenizer.json");
    folder.put(marker);
    folder.put("part-00001-of-00002.gguf");
    folder.put("part-00002-of-00002.gguf");
    // Stray GGUF files are not an opt-in, and an ordinary package must still work.
    TEST_REQUIRE(folder.inspect().backend == backend);

    // Even malformed JSON must prevent falling through to the other package.
    folder.put("adaptive_moe.json", "{");
    const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
    RequireContains(error, "more than one package");
    RequireContains(error, "adaptive_moe.json");
    RequireContains(error, marker);
}

void bare_shards() {
    Folder folder;
    folder.put("part-00001-of-00002.gguf");
    folder.put("part-00002-of-00002.gguf");
    const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
    RequireContains(error, "not a model package");
    TEST_REQUIRE(error.find("adaptive_moe.json") == std::string::npos);
}

void invalid_marker() {
    Folder folder;
    folder.put("config.json");
    folder.put("tokenizer.json");
    folder.put("model.q4nx");
    TEST_REQUIRE(fs::create_directory(folder.path / "adaptive_moe.json"));
    RequireContains(RequireThrows<std::runtime_error>([&] { folder.inspect(); }), "adaptive_moe.json");
}
}  // namespace

int main() {
    RunTest(bare_shards, "two GGUF shards are not a package marker");
    RunTest(disabled_provider, "adaptive manifest without provider");
    RunTest([] { mixed("model.q4nx", "flm"); }, "NPU with adaptive manifest");
    RunTest([] { mixed("genai_config.json", "oga-hipep"); }, "OGA with adaptive manifest");
    RunTest(invalid_marker, "invalid manifest path must not select NPU");
}
