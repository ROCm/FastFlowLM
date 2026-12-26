/// \file assets.cpp
/// \brief The package marker, its sizes and the held handles. Use only synthetic package bytes.
#include "models/qwen4/adaptive/manifest.hpp"
#include "../phi4_core/test_support.hpp"

#ifdef _WIN32
#include "AutoModel/local_model_oga.hpp"
#include "models/qwen4/adaptive/catalog.hpp"
#include "models/qwen4/adaptive/package_files.hpp"
#include "models/qwen4/adaptive/direct_reads.hpp"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#endif

namespace {
using namespace flm::qwen4::adaptive;
using Json = nlohmann::json;

// Real hashlib.sha256 values of the fixture. Nothing here recomputes them.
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

void accept(const std::string& doc, const PackagePins& expected) {
    const auto found = parse_inventory(doc);
    for (size_t i = 0; i < found.size(); ++i)
        TEST_REQUIRE(found[i].bytes == expected[i].bytes && found[i].sha256 == expected[i].sha256);
}

void reject(const std::string& doc) {
    RequireContains(RequireThrows<std::runtime_error>([&] { parse_inventory(doc); }),
                    "adaptive_moe.json");
}

void closed_schema() {
    auto large = pins;
    large[0].bytes = 15092736096ULL;
    large[1].bytes = 11520258240ULL;
    accept(manifest(large).dump(2), large);
    accept(manifest(pins).dump(), pins);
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
    for (size_t i = 0; i < pins.size(); ++i) {
        doc = manifest(pins);
        doc["files"].erase(kAssetNames[i]);
        reject(doc.dump());
        auto other = pins;
        other[i].sha256 = std::string(64, 'G');
        reject(manifest(other).dump());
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
    accept(padded, pins);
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

void preview() {
    Fixture f;
    auto& formats = flm::catalog::local_package_formats();
    const auto it = std::ranges::find(formats, "adaptive_moe.json", &flm::catalog::LocalPackageFormat::marker);
    TEST_REQUIRE(it != formats.end() && !it->read);
    struct Reset {
        flm::catalog::LocalPackageFormat& format;
        ~Reset() { format.read = nullptr; }
    } reset{*it};
    it->read = CatalogReader{};
    const auto inspect = [&] { return flm::catalog::build_local_model_entry(f.path, "qwen4", ""); };
    const auto released = [&](const char* stage) {
        const auto h = CreateFileW((f.path / "adaptive_moe.json").c_str(), GENERIC_WRITE, 0,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), stage);
        CloseHandle(h);
    };
    {
        // Forbid content reads. Only the manifest and file attributes are
        // available to discovery; a real generation cannot be loaded yet.
        struct Close { void operator()(HANDLE h) const { CloseHandle(h); } };
        std::array<std::unique_ptr<void, Close>, 6> held;
        for (size_t i = 0; i < held.size(); ++i) {
            const auto h = CreateFileW((f.path / kAssetNames[i]).c_str(), GENERIC_READ, 0,
                                       nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            TEST_REQUIRE(h != INVALID_HANDLE_VALUE);
            held[i].reset(h);
        }
        const auto local = inspect();
        const auto& info = local.entry;
        TEST_REQUIRE(info.at("backend") == "adaptive-moe" && info.at("backend_provider") == "flm-adaptive-hip");
        TEST_REQUIRE(info.at("frontend_provider") == "flm-adaptive-hip" && info.at("local") == true);
        TEST_REQUIRE(info.at("default_context_length") == 2048 && info.at("files").size() == 7);
        TEST_REQUIRE(info.at("details").at("think") == false && info.at("tools") == false);
        TEST_REQUIRE(!info.contains("supported_platforms") && !info.contains("file_sources"));
        const auto folder = f.path.string();
        CatalogReader::check_entry(folder, info);
        for (auto key : {"backend", "backend_provider", "frontend_provider", "details", "local", "files"}) {
            auto bad = info;
            bad.erase(key);
            RequireThrows<std::invalid_argument>([&] { CatalogReader::check_entry(folder, bad); });
        }
        for (auto key : {"asr", "base_model", "draft_model_path", "model_kind", "xclbin_folder",
                         "file_sources", "preferred_source", "tools", "vlm"}) {
            auto bad = info;
            bad[key] = true;
            RequireThrows<std::invalid_argument>([&] { CatalogReader::check_entry(folder, bad); });
        }
        auto bad = info;
        bad["details"]["think_toggleable"] = true;
        RequireThrows<std::invalid_argument>([&] { CatalogReader::check_entry(folder, bad); });
        bad = info;
        bad["files"][0] = "../elsewhere";
        RequireThrows<std::invalid_argument>([&] { CatalogReader::check_entry(folder, bad); });
        RequireThrows<std::invalid_argument>([&] { CatalogReader::check_entry("elsewhere", info); });
        released("after discovery");
        RequireThrows<std::system_error>([&] { PackageFiles denied(f.path); });
        released("after denied content access");
    }
    f.put(kAssetNames[1], "bad!");
    inspect(); // same size: other bytes are not detected here, nor claimed to be
    released("after second discovery");
    f.put(kAssetNames[1], "short");
    RequireContains(RequireThrows<std::runtime_error>(inspect), "size");
    released("after wrong length");
    f.put(kAssetNames[1], "ple!");
    auto other = pins;
    ++other[0].bytes;
    f.put("adaptive_moe.json", manifest(other).dump());
    RequireContains(RequireThrows<std::runtime_error>(inspect), "size");
    released("after a manifest for another size");
    f.put("adaptive_moe.json", std::string(4097, ' '));
    RequireContains(RequireThrows<std::runtime_error>(inspect), "size");
    released("after oversized manifest");
}

void generation() {
    Fixture original;
    {
        const PackageFiles held(original.path);
        RequireThrows<std::invalid_argument>([&] { held.directory(); });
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
    }
    original.put("chat_template.jinja", "x");
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(original.path); }), "size");
}

void fail_closed() {
    Fixture f;
    std::stop_source stopped;
    stopped.request_stop();
    RequireContains(RequireThrows<std::runtime_error>([&] {
        PackageFiles bad(f.path, stopped.get_token());
    }), "cancel");
    f.put("adaptive_moe.json", std::string(4097, ' '));
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path); }), "size");
    f.put("adaptive_moe.json", manifest(pins).dump());
    fs::rename(f.path / "tokenizer.json", f.path / "unused");
    RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path); });
    TEST_REQUIRE(fs::create_directory(f.path / "tokenizer.json"));
    RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path); });
}

void conflicts() {
    Fixture f;
    f.put("genai_config.json", "{}");
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path); }), "genai_config.json");
    fs::rename(f.path / "genai_config.json", f.path / "model.q4nx");
    // Even in this standalone target, with no NPU reader registered.
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles::inspect(f.path); }), "model.q4nx");
    fs::rename(f.path / "model.q4nx", f.path / "unused");
    TEST_REQUIRE(fs::create_directory(f.path / "model.q4nx"));
    RequireContains(RequireThrows<std::runtime_error>([&] { PackageFiles bad(f.path); }), "model.q4nx");
}

void direct() {
    Fixture f;
    auto expected = pins;
    expected[0] = {65537, "a6581bdd597005a7b3f9ff114ec0d69ce176b1f0500472fc92b9562d9a1299a9"};
    expected[1] = {8192, "2d2c27876d60c37a05a0cf80efee59a0f14cb9e715ef671afe12957ac82f2b22"};
    std::string bytes(65537, 'A');
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<char>('A' + i / 4096);
    f.put(kAssetNames[0], bytes);
    f.put(kAssetNames[1], std::string(8192, 'p'));
    f.put("adaptive_moe.json", manifest(expected).dump());
    auto held = std::make_shared<PackageFiles>(f.path);
    std::weak_ptr<const PackageFiles> lifetime = held;
    for (const DWORD limit : std::array<DWORD, 2>{0, INFINITE}) {
        RequireThrows<std::invalid_argument>([&] { ReadQueue<DirectReads> bad(held, limit, 1000u); });
        RequireThrows<std::invalid_argument>([&] { ReadQueue<DirectReads> bad(held, 5000u, limit); });
    }
    {
        ReadQueue<DirectReads> queue(held, 5000u, 1000u);
        held.reset();
        TEST_REQUIRE(!lifetime.expired());
        const std::array<ReadRange, 4> ranges{{
            {61440, 4096, {}}, {0, 8192, {}}, {49152, 12288, {}}, {4096, 4096, {}}}};
        int delivered = 0;
        const auto check = [&](const ReadRange& range, std::span<const std::byte> data) {
            TEST_REQUIRE(data.size() == range.bytes);
            TEST_REQUIRE(reinterpret_cast<uintptr_t>(data.data()) % 4096 == 0);
            TEST_REQUIRE(std::memcmp(bytes.data() + range.offset, data.data(), data.size()) == 0);
            ++delivered;
            return Drain::Complete;
        };
        auto bad = ranges;
        bad.back() = {65536, 4096, {}};
        RequireThrows<std::invalid_argument>([&] { queue.read(0, bad, Condition::Normal, {}, check); });
        TEST_REQUIRE(delivered == 0 && queue.submitted_bytes() == 0);
        TEST_REQUIRE(queue.read(0, ranges, Condition::Normal, {}, check) == Drain::Complete);
        TEST_REQUIRE(delivered == 4 && queue.submitted_bytes() == 28672);
        TEST_REQUIRE(queue.read(1, std::span(ranges).subspan(1, 1), Condition::Normal, {},
            [](const auto&, auto data) {
                TEST_REQUIRE(std::ranges::all_of(data, [](auto b) { return b == std::byte{'p'}; }));
                return Drain::Complete;
            }) == Drain::Complete);
        std::array<std::byte, 1152> packed{};
        const auto ple = Iq4Window::ple({57, 54, 0, 57});
        TEST_REQUIRE(read_rows(queue, 1, ple.reads(), packed, Condition::Normal, {}) == Drain::Complete);
        TEST_REQUIRE(queue.submitted_bytes() == 8192);
        for (size_t i = 0; i < packed.size(); ++i)
            TEST_REQUIRE(packed[i] == (i < 3 * 72 ? std::byte{'p'} : std::byte{}));

        // Stop with submissions outstanding, even on a fast local disk
        // where CancelIoEx can race a successful completion.
        std::stop_source stop;
        TEST_REQUIRE(queue.read(0, ranges, Condition::Normal, stop.get_token(),
            [&](const auto& range, auto data) {
                stop.request_stop();
                return check(range, data);
            }) == Drain::Cancelled);
        TEST_REQUIRE(delivered == 5 && queue.submitted_bytes() == 28672);
        TEST_REQUIRE(queue.read(0, ranges, Condition::Pressure, {}, check) == Drain::Complete);
        TEST_REQUIRE(delivered == 9);
    }
    TEST_REQUIRE(lifetime.expired());
}
#endif
} // namespace

int main() {
    RunTest(closed_schema, "versioned six-role manifest, 64-bit lengths and SHA-256 spelling");
    RunTest(wire_format, "bound raw metadata and reject duplicate keys, deep structure and hidden tails");
#ifdef _WIN32
    RunTest(preview, "catalog preview without asset data rights, exact lengths and no hash claim");
    RunTest(generation, "held Windows files deny writes and renames; a wrong size is refused");
    RunTest(fail_closed, "cancel, oversized manifest, missing asset and non-file leave no active generation");
    RunTest(conflicts, "refuse a folder that also carries another package marker");
    RunTest(direct, "held synthetic shards: direct overlapped reads, EOF guard, stop, drain and reuse");
#endif
}
