/// \file assets.cpp
/// \brief A manifest cannot approve itself. Use only synthetic package bytes.
#include "models/qwen4/adaptive/manifest.hpp"
#include "../phi4_core/test_support.hpp"

#ifdef _WIN32
#include "AutoModel/local_model_oga.hpp"
#include "models/qwen4/adaptive/package_files.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#endif

namespace {
using namespace flm::qwen4::adaptive;
using Json = nlohmann::json;

// Independent hashlib.sha256 vectors. The first crosses a read boundary.
const PackagePins pins{{
    {65537, "008ffc88d3c96a9f307524eb361e47c5222a887fc45fa0c1fb8d429c5c23b430"},
    {4, "353618e7a5e2d83c0a41fd98429deb332b22f6c1848c4ef421cf6f55245784be"},
    {2, "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"},
    {12, "7f3e09718ae41f137cdcc109fb5e9c950b6c42587504c01a372c05d834e92550"},
    {17, "13da530bce1606ac0a9aa88bd3cc3bf71e72ddff39c7ca210aa0f929b48dd24a"},
    {15, "7f3de14b4a359865a98f84be7a9314754b7e14e8e23524e2553e4effaa9d18e1"},
}};

Json manifest(const PackagePins& expected) {
    Json doc{{"format", "flm.qwen4.ud-iq2-m"}, {"version", 1}};
    for (size_t i = 0; i < expected.size(); ++i)
        doc["files"][kAssetNames[i]] = {{"bytes", expected[i].bytes}, {"sha256", expected[i].sha256}};
    return doc;
}

void reject(const std::string& doc, const PackagePins& expected = pins) {
    RequireContains(RequireThrows<std::runtime_error>([&] { validate_manifest(doc, expected); }),
                    "adaptive_moe.json");
}

void closed_schema() {
    auto large = pins;
    large[0].bytes = 15092736096ULL;
    large[1].bytes = 11520258240ULL;
    validate_manifest(manifest(large).dump(2), large);
    validate_manifest(manifest(pins).dump(), pins);
    for (const auto& pointer : {"/version", "/format", "/files", "/files/config.json",
                                "/files/config.json/bytes", "/files/config.json/sha256"}) {
        for (const auto& value : Json::array({nullptr, true, "1", 1.0, 2.0, 0, -1, 1e30, Json::array()})) {
            auto doc = manifest(pins);
            doc[Json::json_pointer(pointer)] = value;
            reject(doc.dump());
        }
    }
    auto doc = manifest(pins);
    doc["backend_provider"] = "builtin";
    reject(doc.dump());
    doc = manifest(pins);
    doc["files"]["config.json"]["path"] = "../elsewhere";
    reject(doc.dump());
    doc = manifest(pins);
    doc["files"]["../config.json"] = doc["files"]["config.json"];
    doc["files"].erase("config.json");
    reject(doc.dump());
    doc = manifest(pins);
    std::swap(doc["files"][kAssetNames[0]], doc["files"][kAssetNames[1]]);
    reject(doc.dump());
    for (size_t i = 0; i < pins.size(); ++i) {
        doc = manifest(pins);
        doc["files"].erase(kAssetNames[i]);
        reject(doc.dump());
        auto other = pins;
        other[i].sha256[0] = 'a';
        reject(manifest(other).dump());
        other[i].sha256 = std::string(64, 'G');
        reject(manifest(other).dump(), other);
    }
}

void wire_format() {
    const auto good = manifest(pins).dump();
    for (const auto* key : {"\"version\":", "\"config.json\":", "\"sha256\":"}) {
        auto doc = good;
        doc.insert(doc.find(key), std::string(key) + "null,");
        reject(doc); // a DOM-only check would see the correct last occurrence
    }
    reject("{\"\\u0076ersion\":1," + good.substr(1));
    reject(good + '\0' + "more");
    reject(good + "{}");
    reject("{");
    reject(std::string(1000, '[') + std::string(1000, ']'));
    auto padded = good;
    padded.resize(4096, ' ');
    validate_manifest(padded, pins);
    reject(padded + " ");
}

#ifdef _WIN32
namespace fs = std::filesystem;
struct Fixture {
    const fs::path path = fs::temp_directory_path() /
        ("flm-assets-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    void put(const char* name, const std::string& bytes) const {
        std::ofstream out(path / name, std::ios::binary);
        out << bytes;
        out.close();
        TEST_REQUIRE(out.good());
    }
    Fixture() {
        TEST_REQUIRE(fs::create_directory(path));
        put("adaptive_moe.json", manifest(pins).dump());
        put(kAssetNames[0], std::string(65537, 'a'));
        put(kAssetNames[1], "ple!");
        put("config.json", "{}");
        put("tokenizer.json", "{\"vocab\":[]}");
        put("tokenizer_config.json", "{\"special\":false}");
        put("chat_template.jinja", "{{ messages }}\n");
    }
    ~Fixture() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void generation() {
    Fixture original, copy;
    {
        const PackageFiles held(original.path, pins);
        held.check_current(original.path);
        TEST_REQUIRE(held.text("chat_template.jinja") == "{{ messages }}\n");
        TEST_REQUIRE(held.text("tokenizer.json") == "{\"vocab\":[]}");
        RequireThrows<std::invalid_argument>([&] { held.text(kAssetNames[1]); });
        RequireThrows<std::invalid_argument>([&] { held.text("../config.json"); });
        for (const auto* name : {"adaptive_moe.json", kAssetNames[0], kAssetNames[1], "config.json",
                                 "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}) {
            const auto path = original.path / name;
            std::ofstream writer(path, std::ios::binary | std::ios::app);
            TEST_REQUIRE(!writer);
            std::error_code ec;
            fs::rename(path, original.path / "other", ec);
            TEST_REQUIRE(ec);
        }
        // Same contents and sizes, distinct file objects. Equal digests are not a warm hit.
        RequireContains(RequireThrows<std::runtime_error>([&] { held.check_current(copy.path); }), "changed");
        held.check_current(original.path);
    }
    original.put("config.json", "[]");
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(original.path, pins); }), "SHA-256");
    original.put("config.json", "{}");
    original.put(kAssetNames[0], std::string(65536, 'a') + 'b');
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(original.path, pins); }), "SHA-256");
    // All size checks must finish before hashing even the first shard.
    original.put("chat_template.jinja", "x");
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(original.path, pins); }), "size");
}

void fail_closed() {
    Fixture f;
    std::stop_source stopped;
    stopped.request_stop();
    RequireContains(RequireThrows<std::runtime_error>([&] {
        PackageFiles bad(f.path, pins, stopped.get_token());
    }), "cancel");
    f.put("adaptive_moe.json", std::string(4097, ' '));
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path, pins); }), "size");
    f.put("adaptive_moe.json", manifest(pins).dump());
    fs::rename(f.path / "tokenizer.json", f.path / "unused");
    RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path, pins); });
    TEST_REQUIRE(fs::create_directory(f.path / "tokenizer.json"));
    RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path, pins); });
}

void warm_reentry() {
    Fixture f;
    // Six names resolve to the original objects. Only the final text file
    // differs in identity, not bytes. A shard-only warm check would miss it.
    const auto alias = f.path / "alias";
    TEST_REQUIRE(fs::create_directory(alias));
    for (const auto* name : {"adaptive_moe.json", kAssetNames[0], kAssetNames[1],
                             "config.json", "tokenizer.json", "tokenizer_config.json"})
        fs::create_hard_link(f.path / name, alias / name);
    const auto* last = "chat_template.jinja";
    TEST_REQUIRE(fs::copy_file(f.path / last, alias / last));
    const PackageFiles held(f.path, pins);
    RequireContains(RequireThrows<std::runtime_error>([&] { held.check_current(alias); }), last);
    f.put("genai_config.json", "{}");
    RequireContains(RequireThrows<std::runtime_error>([&] { held.check_current(f.path); }), "genai_config.json");
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path, pins); }), "genai_config.json");
}
#endif
} // namespace

int main() {
    RunTest(closed_schema, "versioned six-role manifest, 64-bit lengths and independent SHA-256 pins");
    RunTest(wire_format, "bound raw metadata and reject duplicate keys, deep structure and hidden tails");
#ifdef _WIN32
    RunTest(generation, "held Windows files: warm identity, denied writes/renames and corrupt final byte");
    RunTest(fail_closed, "cancel, oversized manifest, missing asset and non-file leave no active generation");
    RunTest(warm_reentry, "refuse a replaced template or a new conflicting marker on warm re-entry");
#endif
}
