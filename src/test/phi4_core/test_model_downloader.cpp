#include "download_model.hpp"
#include "model_downloader.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

// The corelib model is packaged differently from its FastFlowLM namesake --
// AMD's Q4_G128 GGUF against an NPU2/Q4NX build -- so it is a separate tag, and the
// "-core" suffix is what routes it to the corelib kernels.
constexpr const char* kCoreTag = "phi4-mini-it-core:4b";
constexpr const char* kFlmTag = "phi4-mini-it:4b";
// The tag is the model_info.json key and the directory name, so all three read
// alike and nothing has to redirect between them.
constexpr const char* kCoreModelInfoKey = "phi4-mini-it-core:4b";
constexpr const char* kCoreDirName = "phi4-mini-it-core";
constexpr const char* kAmdRevision = "812448440ca39fa1a18e1f0f874c18dfdc5be075";
constexpr const char* kMicrosoftRevision = "cfbefacb99257ffa30c83adab238a50856ac3083";

/// \brief the shipped catalog entry as the machine that can run it resolves it
/// \param tag the model tag to resolve
/// \param platform the NPU generation to resolve it for
/// \note Goes through model_list so these tests exercise the real filtering
///       path rather than the raw JSON, with a corelib build's backend list --
///       a tag whose flow this build lacks, or whose silicon this is not, is
///       pruned.
nlohmann::json ResolvedModel(const char* tag, const char* platform) {
    std::string path = FLM_SOURCE_DIR "/model_list.json";
    std::string exe_dir = ".";
    model_list models(path, exe_dir, platform, {"flm", "core"});
    TEST_REQUIRE(models.is_model_supported(tag));
    return models.get_model_info(tag).second;
}

nlohmann::json ReadJson(const fs::path& path) {
    std::ifstream stream(path);
    TEST_REQUIRE(stream.is_open());
    return nlohmann::json::parse(stream);
}

void Write(const fs::path& path, std::string_view bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    TEST_REQUIRE(stream.good());
}

std::string Read(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::size_t CountOccurrences(std::string_view text, std::string_view needle) {
    std::size_t count = 0;
    for (std::size_t position = text.find(needle); position != std::string_view::npos;
         position = text.find(needle, position + needle.size())) {
        ++count;
    }
    return count;
}

fs::path TempDirectory(std::string_view name) {
    const auto path = fs::temp_directory_path() / ("flm-task5-" + std::string(name));
    std::error_code ignored;
    fs::remove_all(path, ignored);
    fs::create_directories(path);
    return path;
}

std::string FileUrl(const fs::path& path) {
    std::string value = fs::absolute(path).generic_string();
#ifdef _WIN32
    return "file:///" + value;
#else
    return "file://" + value;
#endif
}

void TestCoreCatalogHasExactlyFourFilesAndExpectedDirectoryName() {
    const auto model = ResolvedModel(kCoreTag, "dev04");
    const std::vector<std::string> expected = {
        "Phi-4-mini-instruct-Q4_G128.gguf", "tokenizer.json",
        "tokenizer_config.json", "config.json"};
    TEST_REQUIRE(model.at("name") == kCoreDirName);
    // The tag is the key, so there is nothing to redirect.
    TEST_REQUIRE(!model.contains("model_info_key"));
    TEST_REQUIRE(std::string(kCoreTag) == kCoreModelInfoKey);
    TEST_REQUIRE(model.at("backend") == "core");
    TEST_REQUIRE(model.at("files").get<std::vector<std::string>>() == expected);
    TEST_REQUIRE(model.at("size").get<std::uint64_t>() == 3253347291ULL);
}

void TestGgufUrlContainsAmdRevisionAndFilename() {
    const auto model = ResolvedModel(kCoreTag, "dev04");
    const auto source = resolve_file_source(model, "Phi-4-mini-instruct-Q4_G128.gguf", false);
    TEST_REQUIRE(source.url == std::string("https://huggingface.co/amd/Phi-4-mini-instruct-Q4_G128-GGUF/resolve/") +
                                  kAmdRevision + "/Phi-4-mini-instruct-Q4_G128.gguf?download=true");
    TEST_REQUIRE(source.use_hf_token);
}

void TestThreeFrontendUrlsContainMicrosoftRevisionAndFilename() {
    const auto model = ResolvedModel(kCoreTag, "dev04");
    for (const std::string filename : {"tokenizer.json", "tokenizer_config.json", "config.json"}) {
        const auto source = resolve_file_source(model, filename, false);
        TEST_REQUIRE(source.url == std::string("https://huggingface.co/microsoft/Phi-4-mini-instruct/resolve/") +
                                      kMicrosoftRevision + "/" + filename + "?download=true");
        TEST_REQUIRE(!source.use_hf_token);
    }
}

void TestExistingSingleSourceEntryKeepsItsCurrentUrl() {
    // The FastFlowLM phi4, which a corelib build still lists and still runs on
    // the flm kernels: nothing about the corelib tag may reach it.
    const auto model = ResolvedModel(kFlmTag, "aie2p");
    TEST_REQUIRE(model.at("backend") == "flm");
    TEST_REQUIRE(model.at("name") == "Phi4-mini-Instruct-NPU2");
    TEST_REQUIRE(!model.contains("file_sources"));
    TEST_REQUIRE(!model.contains("model_info_key"));
    const auto source = resolve_file_source(model, "config.json", false);
    TEST_REQUIRE(source.url ==
                 "https://huggingface.co/FastFlowLM/Phi4-mini-Instruct-NPU2/resolve/main/config.json?download=true");
}

void TestUnknownFileSourceKeyAndMissingUrlOrRevisionFail() {
    nlohmann::json model = {
        {"url", "https://example.invalid/base"},
        {"files", {"config.json"}},
        {"file_sources", {{"unknown.json", {{"url", "https://example.invalid/source"},
                                              {"revision", std::string(40, 'a')}}}}}};
    RequireContains(RequireThrows([&] { resolve_file_source(model, "config.json", false); }),
                    "unknown file_sources key");

    model["file_sources"] = {{"config.json", {{"revision", std::string(40, 'a')}}}};
    RequireContains(RequireThrows([&] { resolve_file_source(model, "config.json", false); }), "url");
    model["file_sources"] = {{"config.json", {{"url", "https://example.invalid/source"}}}};
    RequireContains(RequireThrows([&] { resolve_file_source(model, "config.json", false); }), "revision");
    model["file_sources"] = {{"config.json", {{"url", "https://example.invalid/source"},
                                               {"revision", "NOT-A-COMMIT"}}}};
    RequireContains(RequireThrows([&] { resolve_file_source(model, "config.json", false); }), "revision");
}

void TestActualCoreCatalogTreatsPinnedConfigWithoutFlmVersionAsCompatible() {
    const auto root = TempDirectory("actual-catalog-version");
    // Take the resolved entry and re-home it in a temp catalog, under the same
    // family: the tag is what says these are corelib artifacts.
    const auto model = ResolvedModel(kCoreTag, "dev04");
    const nlohmann::json catalog = {
        {"model_path", "models"},
        {"models", {{"phi4-mini-it-core", {{"4b", model}}}}}};
    const auto catalog_path = root / "model_list.json";
    Write(catalog_path, catalog.dump());
    std::string catalog_string = catalog_path.string();
    std::string root_string = root.string();
    // The tag names the corelib flow and the entry the next generation, so say
    // both are here.
    model_list models(catalog_string, root_string, "dev04", {"flm", "core"});
    const auto model_path = root / "models" / kCoreDirName;
    for (const auto& filename : model.at("files")) {
        Write(model_path / filename.get<std::string>(), "placeholder");
    }
    Write(model_path / "config.json",
          R"({"architectures":["Phi3ForCausalLM"],"model_type":"phi3"})");

    ModelDownloader downloader(models);
    TEST_REQUIRE(downloader.is_model_downloaded(kCoreTag, true, true) ==
                 ModelDownloader::ModelStatus::Ready);
}

void TestModelInfoHasExactSizeAndSha256ForEveryRequiredFile() {
    const auto all_info = ReadJson(FLM_SOURCE_DIR "/model_info.json");
    const auto& records = all_info.at(kCoreModelInfoKey);
    const std::vector<std::tuple<std::string, std::uint64_t, std::string>> expected = {
        {"Phi-4-mini-instruct-Q4_G128.gguf", 3237817760ULL, "dcd7eb744eb2b1286f0c0f0c53fb9f44a1b8a6dc4bee9640d18e89665c005a6d"},
        {"tokenizer.json", 15524095ULL, "382cc235b56c725945e149cc25f191da667c836655efd0857b004320e90e91ea"},
        {"tokenizer_config.json", 2932ULL, "9c9b6bc0c94d95f69f826c41069a3e8b387ac3ced89601d201886e99240ac9db"},
        {"config.json", 2504ULL, "ac65d86061d3d0d704ee2511fd0eb8713ef19eb6eedba17c3080a4165d5b933b"}};
    TEST_REQUIRE(records.size() == expected.size());
    std::uint64_t total = 0;
    for (const auto& [path, size, sha256] : expected) {
        const auto match = std::find_if(records.begin(), records.end(), [&](const auto& record) {
            return record.at("path") == path;
        });
        TEST_REQUIRE(match != records.end());
        TEST_REQUIRE(match->at("size").get<std::uint64_t>() == size);
        TEST_REQUIRE(match->at("sha256") == sha256);
        total += size;
    }
    TEST_REQUIRE(total == 3253347291ULL);
}

struct DownloaderFixture {
    fs::path root = TempDirectory("ready");
    fs::path catalog_path = root / "model_list.json";
    fs::path info_path = root / "model_info.json";
    std::string catalog_string;
    std::string root_string;
    model_list models;

    DownloaderFixture()
        : catalog_string(catalog_path.string()), root_string(root.string()), models() {
        const nlohmann::json catalog = {
            {"model_path", "models"},
            {"models", {{"test-model", {{"1b", {
                {"name", "test-model"}, {"url", "https://example.invalid/repo"},
                {"file_url", "https://example.invalid/api"}, {"flm_min_version", "1.0.3"},
                {"details", {{"family", "phi4"}}},
                // Present but empty: this is what marks the entry as
                // pinned-upstream, and the per-file lookup is expected to fail
                // on it rather than the entry silently going unverified.
                {"file_sources", nlohmann::json::object()},
                {"files", {"config.json", "a.bin", "b.bin", "c.bin"}}
            }}}}}}};
        const nlohmann::json info = {{"test-model:1b", {
            {{"path", "config.json"}, {"size", 57}, {"sha256", "b8bfba5e42c4cb0b8660ea39fec6fefafddc42fb6a0b17d472177fb7683b2290"}},
            {{"path", "a.bin"}, {"size", 5}, {"sha256", "8ed3f6ad685b959ead7022518e1af76cd816f8e8ec7ccdda1ed4018e8f2223f8"}},
            {{"path", "b.bin"}, {"size", 4}, {"sha256", "f44e64e75f3948e9f73f8dfa94721c4ce8cbb4f265c4790c702b2d41cfbf2753"}},
            {{"path", "c.bin"}, {"size", 5}, {"sha256", "be9d587defa1f0c09ef49eb17e206983a5f8f8289e4281860bd0ee5a19592c67"}}
        }}};
        Write(catalog_path, catalog.dump());
        Write(info_path, info.dump());
#ifdef _WIN32
        _putenv_s("FLM_MODELINFO_PATH", info_path.string().c_str());
#else
        setenv("FLM_MODELINFO_PATH", info_path.string().c_str(), 1);
#endif
        models = model_list(catalog_string, root_string);
    }

    fs::path model_path() const { return root / "models" / "test-model"; }
    void WriteValidFiles() const {
        Write(model_path() / "config.json",
              R"({"architectures":["Phi3ForCausalLM"],"model_type":"phi3"})");
        Write(model_path() / "a.bin", "alpha");
        Write(model_path() / "b.bin", "beta");
        Write(model_path() / "c.bin", "gamma");
    }
};

void TestModelIsReadyOnlyWhenAllFourFinalFilesValidate() {
    DownloaderFixture fixture;
    fixture.WriteValidFiles();
    ModelDownloader downloader(fixture.models);
    TEST_REQUIRE(downloader.is_model_downloaded("test-model:1b") == ModelDownloader::ModelStatus::Ready);
    Write(fixture.model_path() / "b.bin", "BETA");
    TEST_REQUIRE(downloader.is_model_downloaded("test-model:1b") == ModelDownloader::ModelStatus::Missing);
}

void TestCatalogFileRecordsDoNotNeedGlobalMetadata() {
    DownloaderFixture fixture;
    fixture.WriteValidFiles();
    auto catalog = ReadJson(fixture.catalog_path);
    catalog["models"]["test-model"]["1b"]["file_records"] =
        ReadJson(fixture.info_path).at("test-model:1b");
    auto& records = catalog["models"]["test-model"]["1b"]["file_records"];
    records[1]["lfs"] = {{"oid", records[1]["sha256"]}};
    records[1].erase("sha256");
    records[2]["oid"] = download_utils::calculate_git_blob_oid((fixture.model_path() / "b.bin").string());
    records[2].erase("sha256");
    for (auto& record : records) {
        auto& hash = record.contains("sha256") ? record["sha256"] :
                     record.contains("lfs") ? record["lfs"]["oid"] : record["oid"];
        auto value = hash.get<std::string>();
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        hash = value;
    }
    Write(fixture.catalog_path, catalog.dump());
    fs::remove(fixture.info_path);
    fixture.models = model_list(fixture.catalog_string, fixture.root_string);
    ModelDownloader downloader(fixture.models);
    TEST_REQUIRE(downloader.is_model_downloaded("test-model:1b") == ModelDownloader::ModelStatus::Ready);
    Write(fixture.model_path() / "b.bin", "BETA");
    TEST_REQUIRE(downloader.is_model_downloaded("test-model:1b") == ModelDownloader::ModelStatus::Missing);
}

void TestPartFileNeverMakesModelReady() {
    DownloaderFixture fixture;
    fixture.WriteValidFiles();
    fs::rename(fixture.model_path() / "c.bin", fixture.model_path() / "c.bin.part");
    ModelDownloader downloader(fixture.models);
    TEST_REQUIRE(downloader.is_model_downloaded("test-model:1b") == ModelDownloader::ModelStatus::Missing);
}

void TestLegacyReadyCheckDoesNotHashOrDeleteWeights() {
    const auto root = TempDirectory("legacy-ready");
    const auto catalog_path = root / "model_list.json";
    const auto info_path = root / "model_info.json";
    const nlohmann::json catalog = {
        {"model_path", "models"},
        {"models", {{"legacy-model", {{"1b", {
            {"name", "legacy-model"}, {"url", "https://example.invalid/repo"},
            {"file_url", "https://example.invalid/api"}, {"flm_min_version", "1.0.3"},
            {"files", {"config.json", "model.bin"}}
        }}}}}}};
    const nlohmann::json info = {{"legacy-model:1b", {
        {{"path", "config.json"}, {"size", 23}, {"oid", std::string(40, '0')}},
        {{"path", "model.bin"}, {"size", 8}, {"oid", std::string(40, '0')}}
    }}};
    Write(catalog_path, catalog.dump());
    Write(info_path, info.dump());
#ifdef _WIN32
    _putenv_s("FLM_MODELINFO_PATH", info_path.string().c_str());
#else
    setenv("FLM_MODELINFO_PATH", info_path.string().c_str(), 1);
#endif
    std::string catalog_string = catalog_path.string();
    std::string root_string = root.string();
    model_list models(catalog_string, root_string);
    const auto model_path = root / "models" / "legacy-model";
    Write(model_path / "config.json", R"({"flm_version":"1.0.3"})");
    Write(model_path / "model.bin", "bad-data");

    ModelDownloader downloader(models);
    TEST_REQUIRE(downloader.is_model_downloaded("legacy-model:1b") ==
                 ModelDownloader::ModelStatus::Ready);
    TEST_REQUIRE(Read(model_path / "model.bin") == "bad-data");

    Write(model_path / "config.json", R"({"model_type":"legacy"})");
    TEST_REQUIRE(downloader.is_model_downloaded("legacy-model:1b", true, true) ==
                 ModelDownloader::ModelStatus::Outdated);

    Write(model_path / "config.json",
          R"({"model_type":"legacy","flm_version":null})");
    TEST_REQUIRE(downloader.is_model_downloaded("legacy-model:1b", true, true) ==
                 ModelDownloader::ModelStatus::Outdated);
}

void TestPullAndCheckRejectModelscopeBeforePinnedReadyStateChecks() {
    DownloaderFixture fixture;
    ModelDownloader downloader(fixture.models);
    std::ostringstream output;
    auto* previous = std::cout.rdbuf(output.rdbuf());
    const bool pull_ok = downloader.pull_model("test-model:1b", true);
    const bool check_ok = downloader.check_model("test-model:1b", true, true);
    std::cout.rdbuf(previous);

    TEST_REQUIRE(!pull_ok);
    TEST_REQUIRE(!check_ok);
    TEST_REQUIRE(CountOccurrences(output.str(),
        "pinned Hugging Face per-file sources are required") == 2);
}

void TestCheckHashesPinnedFilesExactlyOnce() {
    DownloaderFixture fixture;
    fixture.WriteValidFiles();
    ModelDownloader downloader(fixture.models);
    std::ostringstream output;
    auto* previous = std::cout.rdbuf(output.rdbuf());
    const bool ok = downloader.check_model("test-model:1b", false, false);
    std::cout.rdbuf(previous);

    TEST_REQUIRE(ok);
    TEST_REQUIRE(CountOccurrences(output.str(), "Checking file:") == 4);
}

void TestStartupStatusDoesNotRehashButCheckStillDoes() {
    // Re-hashing the 4 GB GGUF on every launch cost ~28 s, 62% of startup, and
    // buys nothing a pull-time verification has not already established. The
    // run/serve paths ask for status only; `flm check` remains the full check.
    DownloaderFixture fixture;
    fixture.WriteValidFiles();
    ModelDownloader downloader(fixture.models);

    std::ostringstream fast;
    auto* previous = std::cout.rdbuf(fast.rdbuf());
    const auto fast_status = downloader.is_model_downloaded("test-model:1b", false, true);
    std::cout.rdbuf(previous);
    TEST_REQUIRE(fast_status == ModelDownloader::ModelStatus::Ready);
    TEST_REQUIRE(CountOccurrences(fast.str(), "Checking file:") == 0);

    std::ostringstream full;
    previous = std::cout.rdbuf(full.rdbuf());
    const bool ok = downloader.check_model("test-model:1b", false, false);
    std::cout.rdbuf(previous);
    TEST_REQUIRE(ok);
    TEST_REQUIRE(CountOccurrences(full.str(), "Checking file:") == 4);
}

constexpr const char* kPreferredTag = "pref-model:1b";
constexpr const char* kPhi3Config = R"({"architectures":["Phi3ForCausalLM"],"model_type":"phi3"})";

void UseModelInfo(const fs::path& path) {
#ifdef _WIN32
    _putenv_s("FLM_MODELINFO_PATH", path.string().c_str());
#else
    setenv("FLM_MODELINFO_PATH", path.string().c_str(), 1);
#endif
}

/// \brief an entry whose preferred source and own source are local directories
struct PreferredSourceFixture {
    fs::path root;
    fs::path base_source;
    fs::path preferred_source;
    std::string catalog_string;
    std::string root_string;
    model_list models;

    explicit PreferredSourceFixture(std::string_view name)
        : root(TempDirectory(name)),
          base_source(root / "base" / "resolve"),
          preferred_source(root / "amd" / "resolve") {
        Write(base_source / "config.json", kPhi3Config);
        Write(base_source / "base.gguf", "q8-weights");
        Write(preferred_source / "config.json", kPhi3Config);
        Write(preferred_source / "amd.gguf", "q4");
        const auto record = [](const fs::path& file) {
            return nlohmann::json{{"path", file.filename().string()},
                                  {"size", fs::file_size(file)},
                                  {"sha256", download_utils::calculate_file_sha256(file.string())}};
        };
        const nlohmann::json catalog = {
            {"model_path", "models"},
            {"models", {{"pref-model", {{"1b", {
                {"name", "pref-model"},
                {"url", FileUrl(base_source)},
                {"file_url", "https://example.invalid/api"},
                {"flm_min_version", "1.0.3"},
                {"details", {{"family", "qwen3"}, {"quantization_level", "Q8_0"}}},
                {"file_sources", nlohmann::json::object()},
                {"files", {"config.json", "base.gguf"}},
                {"preferred_source", {
                    {"url", FileUrl(preferred_source)},
                    {"use_hf_token", true},
                    {"details", {{"quantization_level", "Q4_G128"}}},
                    {"files", {"config.json", "amd.gguf"}},
                    {"model_info_key", "pref-model:1b@amd"}}}
            }}}}}}};
        const nlohmann::json info = {
            {"pref-model:1b", {record(base_source / "config.json"),
                               record(base_source / "base.gguf")}},
            {"pref-model:1b@amd", {record(preferred_source / "config.json"),
                                   record(preferred_source / "amd.gguf")}}};
        Write(root / "model_list.json", catalog.dump());
        Write(root / "model_info.json", info.dump());
        UseModelInfo(root / "model_info.json");
        catalog_string = (root / "model_list.json").string();
        root_string = root.string();
        models = model_list(catalog_string, root_string);
    }

    fs::path model_path() const { return root / "models" / "pref-model"; }

    std::vector<std::string> resolved_files() const {
        return models.get_model_info(kPreferredTag).second.at("files").get<std::vector<std::string>>();
    }
};

void TestShippedCoreEntriesPullWhatCorelibDefaultsTo() {
    // corelib's own variants: AMD's Q4 file and no public fallback, but for the
    // ones that AMD ships no Q4 of, which stay on a public file: their Q8_0, and
    // for Hy-MT3 Tencent's own Q8_0 and Q4_K_M. Qwen4-35B-A3B's is AMD's Q4_0 GGUF
    // converted from its ONNX export.
    const std::map<std::string, std::string> public_files = {
        {"qwen3-core:0.6b", "Q8_0"}, {"llama3.2-core:1b", "Q8_0"},
        {"llama3.2-core:3b", "Q8_0"}, {"llama3.1-core:8b", "Q8_0"},
        {"hy-mt3-core:1.8b", "Q8_0"}, {"hy-mt3-core:1.8b-q4km", "Q4_K_M"}};
    const std::set<std::string> amd_q4_0 = {"qwen4-core:35b-a3b"};
    const auto catalog = ReadJson(FLM_SOURCE_DIR "/model_list.json");
    const auto all_info = ReadJson(FLM_SOURCE_DIR "/model_info.json");
    std::set<std::string> amd;
    for (const auto& [family, sizes] : catalog.at("models").items()) {
        if (!family.ends_with("-core")) continue;
        for (const auto& [size, entry] : sizes.items()) {
            const std::string tag = family + ":" + size;
            TEST_REQUIRE(!entry.contains("preferred_source"));
            TEST_REQUIRE(!all_info.contains(tag + "@amd"));
            const auto& records = all_info.at(tag);
            std::uint64_t total = 0;
            for (const auto& file : entry.at("files")) {
                const auto record = std::find_if(records.begin(), records.end(), [&](const auto& value) {
                    return value.at("path") == file;
                });
                TEST_REQUIRE(record != records.end());
                TEST_REQUIRE(record->at("sha256").get<std::string>().size() == 64);
                total += record->at("size").get<std::uint64_t>();
            }
            TEST_REQUIRE(records.size() == entry.at("files").size());
            TEST_REQUIRE(total == entry.at("size").get<std::uint64_t>());

            const bool from_amd =
                entry.at("url").get<std::string>().rfind("https://huggingface.co/amd/", 0) == 0;
            const auto quantization = entry.at("details").at("quantization_level").get<std::string>();
            if (const auto pub = public_files.find(tag); pub != public_files.end()) {
                TEST_REQUIRE(!from_amd);
                TEST_REQUIRE(quantization.starts_with(pub->second));
                continue;
            }
            amd.insert(tag);
            TEST_REQUIRE(from_amd);
            TEST_REQUIRE(entry.at("use_hf_token") == true);
            TEST_REQUIRE(quantization.starts_with(amd_q4_0.contains(tag) ? "Q4_0" : "Q4_G"));
        }
    }
    TEST_REQUIRE(amd == std::set<std::string>({
        "phi4-mini-it-core:4b", "qwen3-core:1.7b", "qwen3-core:4b", "qwen3-core:8b",
        "qwen3.5-core:4b", "qwen3.5-core:9b", "qwen3.6-moe-core:35b-a3b", "qwen3.8-core:27b",
        "gemma4-it-core:e2b", "gemma4-it-core:e4b", "lfm2.5-core:2.6b", "qwen4-core:35b-a3b",
        "hy-mt3-core:1.8b-q4g32"}));
}

const std::vector<std::string> kBaseFiles = {"config.json", "base.gguf"};
const std::vector<std::string> kPreferredFiles = {"config.json", "amd.gguf"};

void TestPreferredSourceResolvesByWhatIsOnDisk() {
    PreferredSourceFixture fixture("preferred-resolve");
    auto info = fixture.models.get_model_info(kPreferredTag).second;
    TEST_REQUIRE(fixture.resolved_files() == kBaseFiles);
    TEST_REQUIRE(!info.contains("preferred_source"));
    TEST_REQUIRE(!resolve_file_source(info, "base.gguf", false).use_hf_token);
    TEST_REQUIRE(fixture.models.preferred_source_files(kPreferredTag) ==
                 std::vector<std::string>{"amd.gguf"});

    Write(fixture.model_path() / "amd.gguf.part", "q");
    TEST_REQUIRE(fixture.resolved_files() == kBaseFiles);

    Write(fixture.model_path() / "amd.gguf", "q4");
    info = fixture.models.get_model_info(kPreferredTag).second;
    TEST_REQUIRE(fixture.resolved_files() == kPreferredFiles);
    TEST_REQUIRE(info.at("details").at("family") == "qwen3");
    TEST_REQUIRE(info.at("details").at("quantization_level") == "Q4_G128");
    TEST_REQUIRE(info.at("model_info_key") == "pref-model:1b@amd");
    const auto source = resolve_file_source(info, "amd.gguf", false);
    TEST_REQUIRE(source.use_hf_token);
    TEST_REQUIRE(source.url == FileUrl(fixture.preferred_source) + "/amd.gguf?download=true");

    fixture.models.choose_source(kPreferredTag, false);
    TEST_REQUIRE(fixture.resolved_files() == kBaseFiles);
    // An independent inventory reader must still describe the files on disk.
    TEST_REQUIRE(std::async(std::launch::async, [&] { return fixture.resolved_files(); }).get() == kPreferredFiles);
    fixture.models.choose_source("pref-model", std::nullopt);
    TEST_REQUIRE(fixture.resolved_files() == kPreferredFiles);
}

void TestPullUsesReachablePreferredSourceAndKeepsItOncePulled() {
    PreferredSourceFixture fixture("preferred-pull");
    ModelDownloader downloader(fixture.models);
    std::ostringstream output;
    auto* previous = std::cout.rdbuf(output.rdbuf());
    const bool pulled = downloader.pull_model(kPreferredTag);
    std::cout.rdbuf(previous);

    TEST_REQUIRE(pulled);
    TEST_REQUIRE(CountOccurrences(output.str(), "Using preferred source") == 1);
    TEST_REQUIRE(Read(fixture.model_path() / "amd.gguf") == "q4");
    TEST_REQUIRE(!fs::exists(fixture.model_path() / "base.gguf"));
    TEST_REQUIRE(fixture.resolved_files() == kPreferredFiles);

    // Pulled already, so an unreachable preferred source changes nothing.
    fs::remove_all(fixture.preferred_source);
    std::ostringstream again;
    previous = std::cout.rdbuf(again.rdbuf());
    const bool repulled = downloader.pull_model(kPreferredTag);
    std::cout.rdbuf(previous);
    TEST_REQUIRE(repulled);
    TEST_REQUIRE(CountOccurrences(again.str(), "Model already downloaded") == 1);
    TEST_REQUIRE(CountOccurrences(again.str(), "Falling back") == 0);
    TEST_REQUIRE(!fs::exists(fixture.model_path() / "base.gguf"));
}

void TestPullFallsBackWhenPreferredSourceIsUnreachable() {
    PreferredSourceFixture fixture("preferred-fallback");
    fs::remove_all(fixture.preferred_source);
    ModelDownloader downloader(fixture.models);
    std::ostringstream output;
    auto* previous = std::cout.rdbuf(output.rdbuf());
    const bool pulled = downloader.pull_model(kPreferredTag);
    std::cout.rdbuf(previous);

    TEST_REQUIRE(pulled);
    TEST_REQUIRE(CountOccurrences(output.str(), "Preferred source is not accessible") == 1);
    TEST_REQUIRE(CountOccurrences(output.str(), "Falling back to: " + FileUrl(fixture.base_source)) == 1);
    TEST_REQUIRE(Read(fixture.model_path() / "base.gguf") == "q8-weights");
    TEST_REQUIRE(!fs::exists(fixture.model_path() / "amd.gguf"));
    TEST_REQUIRE(fixture.resolved_files() == kBaseFiles);
}


constexpr const char* kBaseTag = "base-model:1b";
constexpr const char* kDependantTag = "dep-model:1b";

std::string ConfigWithVersion(const char* model_type, const char* version) {
    return std::string(R"({"model_type":")") + model_type + R"(","flm_version":")" + version + R"("})";
}

/// \brief a base entry and a dependant entry (base_model) served from local directories
struct BaseModelFixture {
    fs::path root;
    std::string catalog_string;
    std::string root_string;
    model_list models;

    static void WriteSource(const fs::path& dir, const std::string& config, const char* weight_name,
                            std::string_view weight) {
        Write(dir / "config.json", config);
        Write(dir / weight_name, weight);
    }

    explicit BaseModelFixture(std::string_view name, bool with_hf_sources = true,
                              nlohmann::json dependant_overrides = nlohmann::json::object(),
                              std::string base_min_version = "1.0.3")
        : root(TempDirectory(name)) {
        const std::string base_config = ConfigWithVersion("qwen3", "1.0.3");
        const std::string dep_config = ConfigWithVersion("dflash", "1.0.3");
        for (const char* where : {"hf", "ms"}) {
            WriteSource(root / where / "base" / "resolve", base_config, "main.bin", "main-weights");
            WriteSource(root / where / "dep" / "resolve", dep_config, "draft.bin", "draft-weights");
        }
        const auto record = [](const fs::path& file) {
            return nlohmann::json{{"path", file.filename().string()},
                                  {"size", fs::file_size(file)},
                                  {"sha256", download_utils::calculate_file_sha256(file.string())}};
        };
        nlohmann::json dependant = {
            {"name", "dep-model"},
            {"base_model", kBaseTag},
            {"url", FileUrl(root / "hf" / "dep" / "resolve")},
            {"ms_url", FileUrl(root / "ms" / "dep" / "resolve")},
            {"file_url", "https://example.invalid/api"},
            {"flm_min_version", "1.0.3"},
            {"details", {{"family", "dep-family"}}},
            {"files", {"config.json", "draft.bin"}}};
        dependant.update(dependant_overrides);
        const nlohmann::json catalog = {
            {"model_path", "models"},
            {"models", {
                {"base-model", {{"1b", {
                    {"name", "base-model"},
                    {"url", FileUrl(root / "hf" / "base" / "resolve")},
                    {"ms_url", FileUrl(root / "ms" / "base" / "resolve")},
                    {"file_url", "https://example.invalid/api"},
                    {"flm_min_version", base_min_version},
                    {"details", {{"family", "qwen3"}}},
                    {"files", {"config.json", "main.bin"}}}}}},
                {"dep-model", {{"1b", dependant}}}}}};
        const nlohmann::json info = {
            {kBaseTag, {record(root / "hf" / "base" / "resolve" / "config.json"),
                        record(root / "hf" / "base" / "resolve" / "main.bin")}},
            {kDependantTag, {record(root / "hf" / "dep" / "resolve" / "config.json"),
                             record(root / "hf" / "dep" / "resolve" / "draft.bin")}}};
        Write(root / "model_list.json", catalog.dump());
        Write(root / "model_info.json", info.dump());
        UseModelInfo(root / "model_info.json");
        if (!with_hf_sources) fs::remove_all(root / "hf");
        catalog_string = (root / "model_list.json").string();
        root_string = root.string();
        models = model_list(catalog_string, root_string);
    }

    fs::path base_path() const { return root / "models" / "base-model"; }
    fs::path dep_path() const { return root / "models" / "dep-model"; }

    void InstallBase(const char* version = "1.0.3") const {
        Write(base_path() / "config.json", ConfigWithVersion("qwen3", version));
        Write(base_path() / "main.bin", "main-weights");
    }
    void InstallDependant() const {
        Write(dep_path() / "config.json", ConfigWithVersion("dflash", "1.0.3"));
        Write(dep_path() / "draft.bin", "draft-weights");
    }
};

void TestInvalidPackageVersionIsNotInstalled() {
    BaseModelFixture fixture("invalid-package-version");
    ModelDownloader downloader(fixture.models);
    for (const char* version : {"", "1.2", "not-a-version"}) {
        fixture.InstallBase(version);
        TEST_REQUIRE(downloader.is_model_downloaded(kBaseTag, true, true) ==
                     ModelDownloader::ModelStatus::Outdated);
    }
    TEST_REQUIRE(downloader.pull_model(kBaseTag));
    TEST_REQUIRE(downloader.is_model_downloaded(kBaseTag, true, true) == ModelDownloader::ModelStatus::Ready);
    // Local config newer than runtime when catalog floor fits runtime is Outdated (repairable by pull).
    fixture.InstallBase("99999999999999.0.0");
    TEST_REQUIRE(downloader.is_model_downloaded(kBaseTag, true, true) == ModelDownloader::ModelStatus::Outdated);
    TEST_REQUIRE(downloader.pull_model(kBaseTag));
    TEST_REQUIRE(downloader.is_model_downloaded(kBaseTag, true, true) == ModelDownloader::ModelStatus::Ready);
    // Catalog floor newer than runtime is Incompatible.
    BaseModelFixture incompat_fixture("incompatible-catalog-version", true, nlohmann::json::object(), "99999999999999.0.0");
    incompat_fixture.InstallBase("99999999999999.0.0");
    ModelDownloader incompat_downloader(incompat_fixture.models);
    TEST_REQUIRE(incompat_downloader.is_model_downloaded(kBaseTag, true, true) ==
                 ModelDownloader::ModelStatus::Incompatible);
}

/// \brief run f with std::cout captured
template <typename F>
std::string Captured(F&& f) {
    std::ostringstream output;
    auto* previous = std::cout.rdbuf(output.rdbuf());
    try { f(); } catch (...) { std::cout.rdbuf(previous); throw; }
    std::cout.rdbuf(previous);
    return output.str();
}

void TestPullPreviewCountsEachPackageWithoutWriting() {
    BaseModelFixture fixture("dry-run");
    ModelDownloader downloader(fixture.models);
    const auto preview = [&](bool force = false) {
        return downloader.preview_pull(kDependantTag, false, force);
    };
    RequireContains(RequireThrows([&] { downloader.preview_pull("model-faker"); }), "Model not found");
    const auto base_bytes = fs::file_size(fixture.root / "hf/base/resolve/config.json") + 12;
    const auto own_bytes = fs::file_size(fixture.root / "hf/dep/resolve/config.json") + 13;
    const auto empty = preview();
    RequireContains(empty, "Total download: " + std::to_string(base_bytes + own_bytes) + " B");
    TEST_REQUIRE(CountOccurrences(empty, "download config.json") == 2);
    TEST_REQUIRE(empty.find(kBaseTag) < empty.find(kDependantTag));
    TEST_REQUIRE(!fs::exists(fixture.root / "models"));
    fixture.InstallBase();
    Write(fixture.dep_path() / "draft.bin.part", "draft");
    RequireContains(preview(), "Total download: " + std::to_string(own_bytes) + " B");
    RequireContains(preview(), ".part");
    TEST_REQUIRE(Read(fixture.dep_path() / "draft.bin.part") == "draft");
    fixture.InstallDependant();
    RequireContains(preview(), "Total download: 0 B");
    RequireContains(preview(true), "Total download: " + std::to_string(own_bytes) + " B");
    fs::remove(fixture.dep_path() / "draft.bin");
    auto info = ReadJson(fixture.root / "model_info.json");
    info[kDependantTag][1]["size"] = 4294967297ULL;
    Write(fixture.root / "model_info.json", info.dump());
    RequireContains(preview(), "Total download: 4294967297 B");
    info[kDependantTag][1]["size"] = -1;
    Write(fixture.root / "model_info.json", info.dump());
    RequireContains(RequireThrows(preview), "invalid download size for draft.bin");
}

void TestPreviewInspectsPinnedFinalsWithoutRepair() {
    DownloaderFixture fixture;
    fixture.WriteValidFiles();
    ModelDownloader downloader(fixture.models);
    Write(fixture.model_path() / "a.bin", "wrong");  // same size as the valid file
    const auto plan = downloader.preview_pull("test-model:1b");
    RequireContains(plan, "download a.bin (5 B)");
    RequireContains(plan, "Total download: 5 B");
    TEST_REQUIRE(Read(fixture.model_path() / "a.bin") == "wrong");
}

void TestPreviewOnlyUsesLocallyDeterminedPreferredSource() {
    PreferredSourceFixture fixture("preferred-preview");
    ModelDownloader downloader(fixture.models);
    const auto preview = [&](bool force = false) {
        return downloader.preview_pull(kPreferredTag, false, force);
    };
    RequireContains(RequireThrows(preview), "offline");
    TEST_REQUIRE(fixture.resolved_files() == kBaseFiles);
    Write(fixture.model_path() / "amd.gguf", "q4");
    RequireContains(preview(), "reuse amd.gguf");
    RequireContains(RequireThrows([&] { preview(true); }), "offline");
}

void TestForcedPreviewKeepsPartFiles() {
    BaseModelFixture fixture("dry-run-force-part");
    fixture.InstallBase();
    fixture.InstallDependant();
    Write(fixture.dep_path() / "draft.bin.part", "draft");
    ModelDownloader downloader(fixture.models);
    RequireContains(downloader.preview_pull(kDependantTag, false, true), "download draft.bin (13 B) [.part");
    TEST_REQUIRE(Read(fixture.dep_path() / "draft.bin.part") == "draft");
    TEST_REQUIRE(Read(fixture.dep_path() / "draft.bin") == "draft-weights");
}

void TestPreviewMatchesPullOnIncompatibleAndOutdatedPackages() {
    // A non-forced pull skips a base whose catalog floor requires a newer FastFlowLM, and still pulls the tag.
    {
        BaseModelFixture fixture("dry-run-incompatible", true, nlohmann::json::object(), "9.9.9");
        ModelDownloader downloader(fixture.models);
        const auto own_bytes = fs::file_size(fixture.root / "hf/dep/resolve/config.json") + 13;
        fixture.InstallBase("9.9.9");
        const auto plan = downloader.preview_pull(kDependantTag);
        RequireContains(plan, "keep installed files");
        RequireContains(plan, "Total download: " + std::to_string(own_bytes) + " B");
        bool pulled = false;
        Captured([&] { pulled = downloader.pull_model(kDependantTag); });
        TEST_REQUIRE(pulled);
        TEST_REQUIRE(Read(fixture.base_path() / "config.json") == ConfigWithVersion("qwen3", "9.9.9"));
        TEST_REQUIRE(Read(fixture.dep_path() / "draft.bin") == "draft-weights");
        // Forced pull replaces even an Incompatible package.
        RequireContains(downloader.preview_pull(kBaseTag, false, true), "download config.json");
        Captured([&] { pulled = downloader.pull_model(kBaseTag, false, true); });
        TEST_REQUIRE(pulled);
        TEST_REQUIRE(Read(fixture.base_path() / "config.json") == ConfigWithVersion("qwen3", "1.0.3"));
    }
    // Stale local config newer than runtime when catalog floor fits runtime is repaired by a normal pull.
    BaseModelFixture fixture("dry-run-status");
    ModelDownloader downloader(fixture.models);
    fixture.InstallBase("9.9.9");
    const auto stale = downloader.preview_pull(kBaseTag);
    RequireContains(stale, "download config.json");
    RequireContains(stale, "reuse main.bin");
    bool pulled = false;
    Captured([&] { pulled = downloader.pull_model(kBaseTag); });
    TEST_REQUIRE(pulled);
    TEST_REQUIRE(Read(fixture.base_path() / "config.json") == ConfigWithVersion("qwen3", "1.0.3"));
    // An outdated base under --modelscope: the stale config is fetched again, the weights are kept.
    fixture.InstallBase("1.0.2");
    const auto outdated = downloader.preview_pull(kBaseTag, true);
    RequireContains(outdated, "download config.json");
    RequireContains(outdated, "reuse main.bin");
    Captured([&] { pulled = downloader.pull_model(kBaseTag, true); });
    TEST_REQUIRE(pulled);
    RequireContains(downloader.preview_pull(kBaseTag, true), "Total download: 0 B");
}

void TestPreviewToleratesDuplicateEntriesLikePull() {
    BaseModelFixture fixture("dry-run-duplicates", true,
                             {{"files", {"config.json", "draft.bin", "draft.bin"}}});
    auto info = ReadJson(fixture.root / "model_info.json");
    info[kDependantTag].push_back(info[kDependantTag][1]);
    info[kDependantTag].push_back({{"path", "unused.bin"}, {"size", 1}});
    info[kDependantTag].push_back({{"path", "unused.bin"}, {"size", 1}});
    Write(fixture.root / "model_info.json", info.dump());
    fixture.InstallBase();
    ModelDownloader downloader(fixture.models);
    TEST_REQUIRE(CountOccurrences(downloader.preview_pull(kDependantTag), "download draft.bin") == 2);
}

void TestBaseModelCatalogRelations() {
    BaseModelFixture fixture("base-catalog");
    TEST_REQUIRE(fixture.models.get_base_model(kDependantTag) == std::string(kBaseTag));
    TEST_REQUIRE(!fixture.models.get_base_model(kBaseTag));
    // the bare family resolves the same way an ordinary tag does
    TEST_REQUIRE(fixture.models.get_base_model("dep-model") == std::string(kBaseTag));
    TEST_REQUIRE(fixture.models.get_dependants(kBaseTag) == std::vector<std::string>{kDependantTag});
    TEST_REQUIRE(fixture.models.get_dependants(kDependantTag).empty());

    // storage is the tag's own folder; loading is from the base's
    TEST_REQUIRE(fs::path(fixture.models.get_model_path(kDependantTag)) == fixture.dep_path());
    TEST_REQUIRE(fs::path(fixture.models.get_load_path(kDependantTag)) == fixture.base_path());
    TEST_REQUIRE(fs::path(fixture.models.get_load_path(kBaseTag)) == fixture.base_path());

    // what the engine side reads out of the entry
    const auto info = fixture.models.get_model_info(kDependantTag).second;
    TEST_REQUIRE(info.at("base_model") == kBaseTag);
    TEST_REQUIRE(fs::path(info.at("base_model_path").get<std::string>()) == fixture.base_path());
    TEST_REQUIRE(fs::path(info.at("draft_model_path").get<std::string>()) == fixture.dep_path());
    TEST_REQUIRE(info.at("xclbin_folder") == "dep-model");
    // an ordinary tag carries none of it
    const auto plain = fixture.models.get_model_info(kBaseTag).second;
    TEST_REQUIRE(!plain.contains("draft_model_path") && !plain.contains("xclbin_folder") &&
                 !plain.contains("base_model"));

    // a draft package that only adds weights can run the base's kernels: an explicit xclbin_folder is kept
    BaseModelFixture shared("base-shared-xclbins", true, {{"xclbin_folder", "base-model"}});
    const auto shared_info = shared.models.get_model_info(kDependantTag).second;
    TEST_REQUIRE(shared_info.at("xclbin_folder") == "base-model");
    TEST_REQUIRE(fs::path(shared_info.at("draft_model_path").get<std::string>()) == shared.dep_path());
}

void TestInvalidBaseModelEntriesAreDropped() {
    // unknown base
    {
        BaseModelFixture fixture("base-unknown", true, {{"base_model", "nope:1b"}});
        TEST_REQUIRE(!fixture.models.is_model_supported(kDependantTag));
        TEST_REQUIRE(fixture.models.is_model_supported(kBaseTag));
    }
    // a base that itself has a base (one level only), and a self reference
    {
        BaseModelFixture fixture("base-chain", true, {{"base_model", kDependantTag}});
        TEST_REQUIRE(!fixture.models.is_model_supported(kDependantTag));
    }
}

void TestPullPullsBaseFirstThenOwnFiles() {
    BaseModelFixture fixture("base-pull");
    ModelDownloader downloader(fixture.models);
    bool pulled = false;
    const auto output = Captured([&] { pulled = downloader.pull_model(kDependantTag); });
    TEST_REQUIRE(pulled);
    const auto base_pos = output.find("Pulling required base model " + std::string(kBaseTag));
    const auto own_pos = output.find("Model: " + std::string(kDependantTag));
    TEST_REQUIRE(base_pos != std::string::npos && own_pos != std::string::npos && base_pos < own_pos);
    TEST_REQUIRE(Read(fixture.base_path() / "main.bin") == "main-weights");
    TEST_REQUIRE(Read(fixture.dep_path() / "draft.bin") == "draft-weights");
    // no duplicate of the base inside the dependant's folder
    TEST_REQUIRE(!fs::exists(fixture.dep_path() / "main.bin"));
    TEST_REQUIRE(downloader.is_model_downloaded(kDependantTag) == ModelDownloader::ModelStatus::Ready);
    // own files only: the missing-files list never includes the base's
    TEST_REQUIRE(downloader.get_missing_files(kDependantTag).empty());
}

void TestPullAbortsWhenBaseCannotBePulled() {
    BaseModelFixture fixture("base-pull-fails");
    fs::remove_all(fixture.root / "hf" / "base");
    ModelDownloader downloader(fixture.models);
    bool pulled = true;
    Captured([&] { pulled = downloader.pull_model(kDependantTag); });
    TEST_REQUIRE(!pulled);
    TEST_REQUIRE(!fs::exists(fixture.dep_path() / "draft.bin"));
}

void TestStatusNeedsBothPackages() {
    BaseModelFixture fixture("base-status");
    ModelDownloader downloader(fixture.models);
    using Status = ModelDownloader::ModelStatus;
    fixture.InstallDependant();
    // own package alone: not ready, the base is missing
    TEST_REQUIRE(downloader.is_model_downloaded(kDependantTag, true, true) == Status::Missing);
    fixture.InstallBase();
    TEST_REQUIRE(downloader.is_model_downloaded(kDependantTag, true, true) == Status::Ready);
    // partial base: a weight file is gone
    fs::remove(fixture.base_path() / "main.bin");
    TEST_REQUIRE(downloader.is_model_downloaded(kDependantTag, true, true) == Status::Missing);
    TEST_REQUIRE(downloader.is_model_downloaded(kBaseTag, true, true) == Status::Missing);
    // outdated base: config.json from an older FLM
    fixture.InstallBase("1.0.2");
    TEST_REQUIRE(downloader.is_model_downloaded(kDependantTag, true, true) == Status::Outdated);
    // the base's status is unchanged by the dependant being absent
    fs::remove_all(fixture.dep_path());
    fixture.InstallBase();
    TEST_REQUIRE(downloader.is_model_downloaded(kBaseTag, true, true) == Status::Ready);
    TEST_REQUIRE(downloader.is_model_downloaded(kDependantTag, true, true) == Status::Missing);
}

void TestCheckReportsAnIncompleteBase() {
    BaseModelFixture fixture("base-check");
    fixture.InstallDependant();
    ModelDownloader downloader(fixture.models);
    bool ok = true;
    const auto output = Captured([&] { ok = downloader.check_model(kDependantTag, false, true); });
    TEST_REQUIRE(!ok);
    TEST_REQUIRE(output.find("Base model incomplete: " + std::string(kBaseTag)) != std::string::npos);
}

void TestRemovingBaseWarnsAndRemovingDependantKeepsBase() {
    BaseModelFixture fixture("base-remove");
    fixture.InstallBase();
    fixture.InstallDependant();
    ModelDownloader downloader(fixture.models);

    // removing the dependant keeps the base
    bool removed = false;
    Captured([&] { removed = downloader.remove_model(kDependantTag); });
    TEST_REQUIRE(removed);
    TEST_REQUIRE(!fs::exists(fixture.dep_path()));
    TEST_REQUIRE(fs::exists(fixture.base_path() / "main.bin"));
    TEST_REQUIRE(downloader.installed_dependants(kBaseTag).empty());

    // removing the base with an installed dependant warns and never cascades
    fixture.InstallDependant();
    TEST_REQUIRE(downloader.installed_dependants(kBaseTag) == std::vector<std::string>{kDependantTag});
    const auto output = Captured([&] { removed = downloader.remove_model(kBaseTag); });
    TEST_REQUIRE(removed);
    TEST_REQUIRE(output.find("Installed model " + std::string(kDependantTag) + " requires " + kBaseTag) !=
                 std::string::npos);
    TEST_REQUIRE(!fs::exists(fixture.base_path()));
    TEST_REQUIRE(fs::exists(fixture.dep_path() / "draft.bin"));
    TEST_REQUIRE(downloader.is_model_downloaded(kDependantTag, true, true) ==
                 ModelDownloader::ModelStatus::Missing);
}

void TestRemovingAModelRemovesTheFoldersOfItsFiles() {
    BaseModelFixture fixture("nested-remove", true,
                             {{"files", {"config.json", "draft.bin", "decoder/model.onnx"}}});
    fixture.InstallDependant();
    Write(fixture.dep_path() / "decoder" / "model.onnx", "graph");
    Write(fixture.dep_path() / "decoder" / "model.onnx.data.part", "partial");
    ModelDownloader downloader(fixture.models);
    bool removed = false;
    Captured([&] { removed = downloader.remove_model(kDependantTag); });
    TEST_REQUIRE(removed);
    TEST_REQUIRE(!fs::exists(fixture.dep_path()));

    // a folder that holds none of the model's files is not the model's to delete
    fixture.InstallDependant();
    Write(fixture.dep_path() / "notes" / "mine.txt", "keep");
    Captured([&] { removed = downloader.remove_model(kDependantTag); });
    TEST_REQUIRE(!removed);
    TEST_REQUIRE(Read(fixture.dep_path() / "notes" / "mine.txt") == "keep");
}

void TestOnlyFoldersInsideTheModelDirectoryAreRemoved() {
    TEST_REQUIRE(model_file_folder("decoder/model.onnx") == std::string("decoder"));
    TEST_REQUIRE(model_file_folder("./vision//x.bin") == std::string("vision"));
    TEST_REQUIRE(model_file_folder("vision/../decoder/model.onnx") == std::string("decoder"));
    // at the top of the model directory, or outside it
    for (const char* file : {"config.json", "./config.json", "vision/../config.json", "", ".",
                             "/vision/x.bin", "//server/share/x.bin", "../vision/x.bin",
                             "vision/../../x.bin"}) {
        TEST_REQUIRE(!model_file_folder(file));
    }
#ifdef _WIN32
    for (const char* file : {"\\vision\\x.bin", "C:vision/x.bin", "C:/vision/x.bin", "D:x.bin"}) {
        TEST_REQUIRE(!model_file_folder(file));
    }
#endif

    // ./decoder/model.onnx takes decoder/ with it, not the whole model directory
    BaseModelFixture fixture("dotted-remove", true,
                             {{"files", {"config.json", "draft.bin", "./decoder/model.onnx"}}});
    fixture.InstallDependant();
    Write(fixture.dep_path() / "decoder" / "model.onnx", "graph");
    Write(fixture.dep_path() / "notes" / "mine.txt", "keep");
    ModelDownloader downloader(fixture.models);
    bool removed = true;
    Captured([&] { removed = downloader.remove_model(kDependantTag); });
    TEST_REQUIRE(!removed);
    TEST_REQUIRE(!fs::exists(fixture.dep_path() / "decoder"));
    TEST_REQUIRE(!fs::exists(fixture.dep_path() / "draft.bin"));
    TEST_REQUIRE(Read(fixture.dep_path() / "notes" / "mine.txt") == "keep");
}

void TestModelscopeFlagReachesTheBase() {
    // Only the ModelScope sources exist: both pulls can succeed only if the flag
    // reaches the base as well as the dependant.
    BaseModelFixture fixture("base-modelscope", /*with_hf_sources=*/false);
    ModelDownloader downloader(fixture.models);
    bool pulled = false;
    Captured([&] { pulled = downloader.pull_model(kDependantTag, /*use_modelscope=*/true); });
    TEST_REQUIRE(pulled);
    TEST_REQUIRE(Read(fixture.base_path() / "main.bin") == "main-weights");
    TEST_REQUIRE(Read(fixture.dep_path() / "draft.bin") == "draft-weights");
}

void TestShippedCatalogDeclaresTheDflashDependant() {
    std::string path = FLM_SOURCE_DIR "/model_list.json";
    std::string exe_dir = ".";
    model_list models(path, exe_dir, "aie2p", {"flm"});
    const char* dflash = "nemotron3.5-bolt-dflash:e4b";
    TEST_REQUIRE(models.is_model_supported(dflash));
    TEST_REQUIRE(models.get_base_model(dflash) == std::string("nemotron3.5-bolt:e4b"));
    const auto info = models.get_model_info(dflash).second;
    TEST_REQUIRE(info.at("name") == "Nemotron-3.5-Bolt-E4B-DFlash-NPU2");
    TEST_REQUIRE(info.at("details").at("family") == "gemma4e-dflash");
    TEST_REQUIRE(info.at("xclbin_folder") == "Nemotron-3.5-Bolt-E4B-DFlash-NPU2");
    TEST_REQUIRE(info.at("files").get<std::vector<std::string>>() ==
                 (std::vector<std::string>{"config.json", "dflash_weight.q4nx"}));
    // the base entry is the shipped plain-decode tag, untouched
    const auto base = models.get_model_info("nemotron3.5-bolt:e4b").second;
    TEST_REQUIRE(base.at("name") == "Nemotron-3.5-Bolt-E4B-NPU2");
    TEST_REQUIRE(!base.contains("base_model") && !base.contains("draft_model_path"));
    // the flash variant shares the base and the draft package with the plain DFlash tag
    const char* dflash_flash = "nemotron3.5-bolt-dflash-flash:e4b";
    TEST_REQUIRE(models.is_model_supported(dflash_flash));
    TEST_REQUIRE(models.get_base_model(dflash_flash) == std::string("nemotron3.5-bolt:e4b"));
    const auto flash = models.get_model_info(dflash_flash).second;
    TEST_REQUIRE(flash.at("name") == "Nemotron-3.5-Bolt-E4B-DFlash-NPU2");
    TEST_REQUIRE(flash.at("details").at("family") == "gemma4e-dflash-flash");
    TEST_REQUIRE(flash.at("xclbin_folder") == "Nemotron-3.5-Bolt-E4B-DFlash-NPU2");
    TEST_REQUIRE(flash.at("default_context_length") == 1024);
    TEST_REQUIRE(flash.at("max_prefill_len") == 1024);
    const auto labels = flash.at("label").get<std::vector<std::string>>();
    TEST_REQUIRE(std::find(labels.begin(), labels.end(), "single-turn") != labels.end());
    TEST_REQUIRE(std::find(labels.begin(), labels.end(), "tool-calling") == labels.end());
    // a platform without the base prunes the dependant with it
    model_list dev04(path, exe_dir, "dev04", {"flm"});
    TEST_REQUIRE(!dev04.is_model_supported(dflash));
    TEST_REQUIRE(!dev04.is_model_supported(dflash_flash));

    // Qwen3.8 with the DFlash 2 draft: the same engine, the base's kernels (no xclbin copy), the draft package only
    // adds weights
    const char* q38 = "qwen3.8-dflash2:27b";
    TEST_REQUIRE(models.is_model_supported(q38));
    TEST_REQUIRE(models.get_base_model(q38) == std::string("qwen3.8-mtp:27b"));
    const auto q38_info = models.get_model_info(q38).second;
    TEST_REQUIRE(q38_info.at("name") == "Qwen3.8-27B-DFlash2-NPU2");
    TEST_REQUIRE(q38_info.at("details").at("family") == "qwen3.8-dflash2");
    TEST_REQUIRE(q38_info.at("xclbin_folder") == "Qwen3.8-27B-NPU2");
    TEST_REQUIRE(q38_info.at("files").get<std::vector<std::string>>() ==
                 (std::vector<std::string>{"config.json", "dflash_weight.q4nx"}));
    TEST_REQUIRE(models.get_model_info("qwen3.8-mtp:27b").second.at("name") == "Qwen3.8-27B-NPU2");

    // Inkling-2-Mini with the DFlash2 drafter: the same engine and kernel folder as the base; the draft package holds
    // the drafter and the token ids of its pruned head
    const char* ink = "inkling-2-dflash2:mini";
    TEST_REQUIRE(models.is_model_supported(ink));
    TEST_REQUIRE(models.get_base_model(ink) == std::string("inkling-2:mini"));
    const auto ink_info = models.get_model_info(ink).second;
    TEST_REQUIRE(ink_info.at("name") == "Inkling-2-Mini-DFlash2-NPU2");
    TEST_REQUIRE(ink_info.at("details").at("family") == "inkling-2-dflash2");
    TEST_REQUIRE(ink_info.at("xclbin_folder") == "Inkling-2-Mini-NPU2");
    TEST_REQUIRE(ink_info.at("files").get<std::vector<std::string>>() ==
                 (std::vector<std::string>{"config.json", "dflash_weight.q4nx", "draft_vocab.txt"}));
    const auto ink_base = models.get_model_info("inkling-2:mini").second;
    TEST_REQUIRE(ink_base.at("name") == "Inkling-2-Mini-NPU2");
    TEST_REQUIRE(!ink_base.contains("base_model") && !ink_base.contains("draft_model_path"));
    TEST_REQUIRE(!dev04.is_model_supported(ink));

    // Gemma4-E4B with the Gemma4 MTP NPU assistant: base weights from gemma4-it:e4b, draft package holds
    // config.json + mtp_weight.q4nx, and its flash variant shares both packages.
    const char* mtp = "gemma4-mtp:e4b";
    TEST_REQUIRE(models.is_model_supported(mtp));
    TEST_REQUIRE(models.get_base_model(mtp) == std::string("gemma4-it:e4b"));
    const auto mtp_info = models.get_model_info(mtp).second;
    TEST_REQUIRE(mtp_info.at("name") == "Gemma4-E4B-MTP-NPU2");
    TEST_REQUIRE(mtp_info.at("details").at("family") == "gemma4e-dflash");
    TEST_REQUIRE(mtp_info.at("xclbin_folder") == "Gemma4-E4B-MTP-NPU2");
    TEST_REQUIRE(mtp_info.at("files").get<std::vector<std::string>>() ==
                 (std::vector<std::string>{"config.json", "mtp_weight.q4nx"}));
    const char* mtp_flash = "gemma4e-mtp-flash:e4b";
    TEST_REQUIRE(models.is_model_supported(mtp_flash));
    TEST_REQUIRE(models.get_base_model(mtp_flash) == std::string("gemma4-it:e4b"));
    const auto mtp_flash_info = models.get_model_info(mtp_flash).second;
    TEST_REQUIRE(mtp_flash_info.at("name") == "Gemma4-E4B-MTP-NPU2");
    TEST_REQUIRE(mtp_flash_info.at("details").at("family") == "gemma4e-dflash-flash");
    TEST_REQUIRE(mtp_flash_info.at("default_context_length") == 1024);
    TEST_REQUIRE(mtp_flash_info.at("max_prefill_len") == 1024);
    TEST_REQUIRE(!dev04.is_model_supported(mtp));
    TEST_REQUIRE(!dev04.is_model_supported(mtp_flash));
}

download_utils::DownloadRequest Request(const fs::path& source, const fs::path& destination,
                                        std::uint64_t size, std::string hash) {
    return {FileUrl(source), destination, size, download_utils::HashAlgorithm::Sha256, std::move(hash)};
}

void TestResumeAppendsToPartThenAtomicallyPromotes() {
    const auto root = TempDirectory("resume");
    const auto source = root / "source.bin";
    const auto destination = root / "destination.bin";
    Write(source, "abcdefgh");
    Write(destination.string() + ".part", "abcd");
    TEST_REQUIRE(download_utils::download_file_atomic(
        Request(source, destination, 8, "9c56cc51b374c3ba189210d5b6d4bf57790d351c96c47c02190ecf1e430635ab")));
    TEST_REQUIRE(Read(destination) == "abcdefgh");
    TEST_REQUIRE(!fs::exists(destination.string() + ".part"));
}

void TestWrongSizeOrHashNeverReplacesAValidFinalFile() {
    const auto root = TempDirectory("wrong");
    const auto source = root / "source.bin";
    const auto destination = root / "destination.bin";
    Write(source, "ABCDEFGH");
    Write(destination, "abcdefgh");
    TEST_REQUIRE(!download_utils::download_file_atomic(
        Request(source, destination, 8, "9c56cc51b374c3ba189210d5b6d4bf57790d351c96c47c02190ecf1e430635ab")));
    TEST_REQUIRE(Read(destination) == "abcdefgh");
    TEST_REQUIRE(!fs::exists(destination.string() + ".part"));
}

void TestInterruptedTransferKeepsPartForNextResume() {
    const auto root = TempDirectory("interrupted");
    const auto destination = root / "destination.bin";
    Write(destination.string() + ".part", "abcd");
    auto request = Request(root / "missing.bin", destination, 8,
                           "9c56cc51b374c3ba189210d5b6d4bf57790d351c96c47c02190ecf1e430635ab");
    TEST_REQUIRE(!download_utils::download_file_atomic(request));
    TEST_REQUIRE(Read(destination.string() + ".part") == "abcd");
    TEST_REQUIRE(!fs::exists(destination));
}

void TestSuccessfulForceDownloadAtomicallyReplacesFinalFile() {
    const auto root = TempDirectory("replace");
    const auto source = root / "source.bin";
    const auto destination = root / "destination.bin";
    Write(source, "ABCDEFGH");
    Write(destination, "abcdefgh");
    TEST_REQUIRE(download_utils::download_file_atomic(
        Request(source, destination, 8, "9ac2197d9258257b1ae8463e4214e4cd0a578bc1517f2415928b91be4283fc48")));
    TEST_REQUIRE(Read(destination) == "ABCDEFGH");
    TEST_REQUIRE(!fs::exists(destination.string() + ".part"));
}
}  // namespace

int main() {
    RunTest(TestPullPreviewCountsEachPackageWithoutWriting, "read-only pull preview");
    RunTest(TestPreviewInspectsPinnedFinalsWithoutRepair, "preview pinned integrity");
    RunTest(TestPreviewOnlyUsesLocallyDeterminedPreferredSource, "preview offline source selection");
    RunTest(TestForcedPreviewKeepsPartFiles, "forced preview keeps .part files");
    RunTest(TestPreviewMatchesPullOnIncompatibleAndOutdatedPackages, "preview incompatible and outdated packages");
    RunTest(TestPreviewToleratesDuplicateEntriesLikePull, "preview duplicate entries");
    RunTest(TestCatalogFileRecordsDoNotNeedGlobalMetadata, "extension file records");
    RunTest(TestCoreCatalogHasExactlyFourFilesAndExpectedDirectoryName, "core catalog");
    RunTest(TestGgufUrlContainsAmdRevisionAndFilename, "GGUF URL");
    RunTest(TestThreeFrontendUrlsContainMicrosoftRevisionAndFilename, "frontend URLs");
    RunTest(TestExistingSingleSourceEntryKeepsItsCurrentUrl, "legacy URL");
    RunTest(TestUnknownFileSourceKeyAndMissingUrlOrRevisionFail, "source validation");
    RunTest(TestActualCoreCatalogTreatsPinnedConfigWithoutFlmVersionAsCompatible,
            "core pinned config compatibility");
    RunTest(TestModelInfoHasExactSizeAndSha256ForEveryRequiredFile, "model metadata");
    RunTest(TestModelIsReadyOnlyWhenAllFourFinalFilesValidate, "ready integrity");
    RunTest(TestPartFileNeverMakesModelReady, "part is not ready");
    RunTest(TestLegacyReadyCheckDoesNotHashOrDeleteWeights, "legacy ready behavior");
    RunTest(TestPullAndCheckRejectModelscopeBeforePinnedReadyStateChecks,
            "modelscope rejection");
    RunTest(TestCheckHashesPinnedFilesExactlyOnce, "single check verification");
    RunTest(TestStartupStatusDoesNotRehashButCheckStillDoes, "startup status skips rehash");
    RunTest(TestShippedCoreEntriesPullWhatCorelibDefaultsTo, "shipped core sources");
    RunTest(TestPreferredSourceResolvesByWhatIsOnDisk, "preferred source resolution");
    RunTest(TestPullUsesReachablePreferredSourceAndKeepsItOncePulled, "preferred source pull");
    RunTest(TestPullFallsBackWhenPreferredSourceIsUnreachable, "preferred source fallback");
    RunTest(TestBaseModelCatalogRelations, "base_model catalog relations");
    RunTest(TestInvalidBaseModelEntriesAreDropped, "invalid base_model dropped");
    RunTest(TestPullPullsBaseFirstThenOwnFiles, "pull order: base first");
    RunTest(TestPullAbortsWhenBaseCannotBePulled, "pull aborts without base");
    RunTest(TestStatusNeedsBothPackages, "status needs both packages");
    RunTest(TestCheckReportsAnIncompleteBase, "check reports incomplete base");
    RunTest(TestInvalidPackageVersionIsNotInstalled, "invalid package version is not installed");
    RunTest(TestRemovingBaseWarnsAndRemovingDependantKeepsBase, "rm semantics");
    RunTest(TestRemovingAModelRemovesTheFoldersOfItsFiles, "rm removes the folders of its files");
    RunTest(TestOnlyFoldersInsideTheModelDirectoryAreRemoved, "rm stays inside the model directory");
    RunTest(TestModelscopeFlagReachesTheBase, "modelscope flag reaches base");
    RunTest(TestShippedCatalogDeclaresTheDflashDependant, "shipped dflash entry");
    RunTest(TestResumeAppendsToPartThenAtomicallyPromotes, "resume and promote");
    RunTest(TestWrongSizeOrHashNeverReplacesAValidFinalFile, "invalid transfer isolation");
    RunTest(TestInterruptedTransferKeepsPartForNextResume, "interrupted transfer");
    RunTest(TestSuccessfulForceDownloadAtomicallyReplacesFinalFile, "atomic replacement");
}
