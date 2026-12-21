/// \file package.cpp
/// \brief Local package identity must not depend on which execution providers are linked.
#include "AutoModel/local_model_adaptive.hpp"
#include "AutoModel/local_model_oga.hpp"
#include "AutoModel/local_model_npu.hpp"
#include "../phi4_core/test_support.hpp"

#include <algorithm>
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

void reserved_with_reader() {
    auto& formats = flm::catalog::local_package_formats();
    const auto adaptive = std::find_if(formats.begin(), formats.end(), [](const auto& f) {
        return f.marker == "adaptive_moe.json";
    });
    TEST_REQUIRE(adaptive != formats.end() && !adaptive->read);
    struct Reset {
        flm::catalog::LocalPackageFormat& format;
        ~Reset() { format.read = nullptr; }
    } reset{*adaptive};
    int reads = 0;
    adaptive->read = [&](const auto&, const auto&) {
        ++reads;
        return flm::catalog::LocalPackageFacts{};
    };
    for (const auto* other : {"model.q4nx", "genai_config.json", ""}) {
        for (bool dangling : {false, true}) {
            Folder folder;
            folder.put("config.json");
            folder.put("tokenizer.json");
            if (*other) folder.put(other);
            const auto marker = folder.path / adaptive->marker;
            if (dangling) {
                std::error_code error;
                fs::create_symlink(folder.path / "missing", marker, error);
#ifdef _WIN32
                if (error.value() == 1314) continue; // no symlink privilege on this machine
#endif
                TEST_REQUIRE(!error);
            } else {
                TEST_REQUIRE(fs::create_directory(marker));
            }
            const auto error = RequireThrows<std::runtime_error>([&] { folder.inspect(); });
            RequireContains(error, adaptive->marker);
            RequireContains(error, *other ? "more than one package" : "regular file");
            TEST_REQUIRE(reads == 0);
        }
    }
    Folder valid;
    valid.put("adaptive_moe.json");
    valid.inspect();
    TEST_REQUIRE(reads == 1);
}

void local_identity() {
    auto& formats = flm::catalog::local_package_formats();
    const auto adaptive = std::find_if(formats.begin(), formats.end(), [](const auto& f) {
        return f.marker == "adaptive_moe.json";
    });
    TEST_REQUIRE(adaptive != formats.end() && !adaptive->read);
    struct Reset {
        flm::catalog::LocalPackageFormat& format;
        ~Reset() { format.read = nullptr; }
    } reset{*adaptive};
    int reads = 0;
    adaptive->read = [&](const auto&, const auto&) {
        ++reads;
        return flm::catalog::LocalPackageFacts{};
    };
    Folder folder;
    folder.put("adaptive_moe.json");
    folder.put("chat_template.jinja", "{# tools and <think> are not capabilities #}");
    const auto local = folder.inspect();
    TEST_REQUIRE(!local.entry.at("tools").get<bool>() && !local.entry.at("details").at("think").get<bool>());
    TEST_REQUIRE(local.backend == "adaptive-moe" && local.tag.ends_with("-adaptive-moe:local"));
    TEST_REQUIRE(flm::backend::device_for_backend(local.backend).empty()); // provider-off executable
    TEST_REQUIRE(!flm::catalog::build_local_model_entry(folder.path, "qwen4", "", false, false)
                      .entry.at("vlm").get<bool>());
    for (const auto* family : {"qwen4-core", "qwen4-dflash2", "qwen3.5"}) {
        RequireThrows<std::runtime_error>([&] {
            flm::catalog::build_local_model_entry(folder.path, family, "");
        });
    }
    for (bool think : {false, true}) {
        RequireThrows<std::runtime_error>([&] {
            flm::catalog::build_local_model_entry(folder.path, "qwen4", "", think, !think);
        });
    }
    TEST_REQUIRE(reads == 2);
}
}  // namespace

int main() {
    RunTest(bare_shards, "two GGUF shards are not a package marker");
    RunTest(disabled_provider, "adaptive manifest without provider");
    RunTest([] { mixed("model.q4nx", "flm"); }, "NPU with adaptive manifest");
    RunTest([] { mixed("genai_config.json", "oga-hipep"); }, "OGA with adaptive manifest");
    RunTest(invalid_marker, "invalid manifest path must not select NPU");
    RunTest(reserved_with_reader, "reserved marker remains exclusive with a reader");
    RunTest(local_identity, "dedicated text-only family, template capabilities and override rejection before read");
}
