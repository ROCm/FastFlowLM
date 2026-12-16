/// \file test_model_update.cpp
/// \brief `flm list --check-updates` and `flm pull <tag> --update` for oga-hipep models:
///        which newer files of a Hugging Face repo are offered, and how they replace the
///        installed ones.
/// \note  The Hub and the downloads are fakes: no network, no GPU.
#include "model_update.hpp"
#include "../phi4_core/test_support.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace flm::model_update;

const std::string kRepo = "amd/Model_gpuep";
const std::string kPin = std::string(40, 'a');
const std::string kHead = std::string(40, 'b');

/// \brief a stand-in for a hash: equal for equal contents, lower-case hex
std::string Hash(const std::string& contents, char kind) {
    char text[17];
    std::snprintf(text, sizeof text, "%016llx",
                  static_cast<unsigned long long>(std::hash<std::string>{}(kind + contents)));
    return text;
}

/// \brief the files of one revision, by path; "*.data" files are LFS files
using Files = std::map<std::string, std::string>;

bool IsLfs(const std::string& path) { return path.ends_with(".data"); }

nlohmann::json RevisionBody(const std::string& sha, const Files& files) {
    nlohmann::json siblings = nlohmann::json::array();
    for (const auto& [path, contents] : files) {
        nlohmann::json sibling = {{"rfilename", path}, {"size", contents.size()}, {"blobId", Hash(contents, 'g')}};
        if (IsLfs(path)) sibling["lfs"] = {{"sha256", Hash(contents, 's')}, {"size", contents.size()}};
        siblings.push_back(std::move(sibling));
    }
    return {{"sha", sha}, {"lastModified", "2026-12-15T08:00:00.000Z"}, {"siblings", siblings}};
}

/// \brief the model_info.json records of a revision
nlohmann::json Records(const Files& files) {
    nlohmann::json records = nlohmann::json::array();
    for (const auto& [path, contents] : files) {
        nlohmann::json record = {{"type", "file"}, {"path", path}, {"size", contents.size()},
                                 {"oid", Hash(contents, 'g')}};
        if (IsLfs(path)) record["lfs"] = {{"oid", Hash(contents, 's')}, {"size", contents.size()}};
        records.push_back(std::move(record));
    }
    return records;
}

nlohmann::json Entry(const std::string& url, std::vector<std::string> files) {
    return {{"name", "Model_gpuep"}, {"url", url}, {"files", std::move(files)}, {"file_sources", nlohmann::json::object()},
            {"flm_min_version", "1.0.16"}, {"backend", "oga-hipep"}};
}

std::string RuntimeCompatibility(const std::string& min_version) {
    return nlohmann::json{{"schema_version", 1}, {"runtimes", {{"hip-ep", {{"min_version", min_version}}}}}}.dump();
}

std::string Read(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void Write(const fs::path& path, const std::string& contents) {
    fs::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream << contents;
    TEST_REQUIRE(stream.good());
}

/// \brief a model folder with the catalog's revision installed, and a repo whose main is `head`
struct Fixture {
    fs::path dir = fs::temp_directory_path() / ("flm-model-update-" + std::to_string(std::random_device{}()));
    // model_config.json is in the repo but not among the files the catalog installs.
    Files pinned = {{"config.json", "{\"a\":1}"}, {"model.onnx", "graph"}, {"model.onnx.data", "weights-1"},
                    {"model_config.json", "{\"v\":1}"}, {"README.md", "readme 1"}};
    Files head = pinned;
    nlohmann::json entry = Entry("https://huggingface.co/" + kRepo + "/resolve/" + kPin,
                                 {"config.json", "model.onnx", "model.onnx.data"});
    std::vector<std::string> fetched;      // urls asked of the Hub
    std::vector<std::string> downloaded;   // files the update downloaded
    bool hub_answers = true;
    bool downloads_fail = false;
    std::uintmax_t free_space = 1ull << 40;

    Fixture() {
        for (const auto& file : entry.at("files")) {
            Write(dir / file.get<std::string>(), pinned.at(file.get<std::string>()));
        }
    }
    ~Fixture() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }

    Fetch Hub() {
        return [this](const std::string& url, bool) -> download_utils::HttpResponse {
            fetched.push_back(url);
            if (!hub_answers) return {0, {}, "Could not connect to server"};
            if (url == revision_api_url(kRepo, "main")) return {200, RevisionBody(kHead, head).dump(), {}};
            for (const auto& [path, contents] : head) {
                if (url == file_url(kRepo, kHead, path)) return {200, contents, {}};
            }
            return {404, R"({"error":"Entry not found"})", {}};
        };
    }

    Tools Tooling() {
        Tools tools;
        tools.download = [this](const nlohmann::json& downloads) {
            for (const auto& download : downloads) {
                const std::string path = download.at("file");
                TEST_REQUIRE(download.at("url") == file_url(kRepo, kHead, path));
                TEST_REQUIRE(download.at("expected_size") == head.at(path).size());
                TEST_REQUIRE(download.at("oid") == Hash(head.at(path), IsLfs(path) ? 's' : 'g'));
                TEST_REQUIRE(download.at("hash_algorithm") == (IsLfs(path) ? "sha256" : "git_blob_sha1"));
                if (downloads_fail && IsLfs(path)) return false;
                Write(download.at("localpath").get<std::string>(), head.at(path));
                downloaded.push_back(path);
            }
            return true;
        };
        tools.sha256 = [](const fs::path& path) { return Hash(Read(path), 's'); };
        tools.blob_oid = [](const fs::path& path) { return Hash(Read(path), 'g'); };
        tools.free_space = [this](const fs::path&) { return free_space; };
        return tools;
    }

    Check Compare(const std::string& hipep = "0.5.4") {
        return check("model-oga-hipep:1b", entry, Records(pinned), dir, parse_version(hipep), Hub());
    }
};

void TestSourceOfAnEntry() {
    const auto pinned = hf_source(Entry("https://huggingface.co/" + kRepo + "/resolve/" + kPin, {}));
    TEST_REQUIRE(pinned && pinned->repo == kRepo && pinned->ref == kPin && pinned->pinned);
    const auto bare = hf_source(Entry("https://huggingface.co/" + kRepo, {}));
    TEST_REQUIRE(bare && bare->repo == kRepo && bare->ref == "main" && !bare->pinned);
    const auto branch = hf_source(Entry("https://huggingface.co/" + kRepo + "/resolve/flm_1.0.16", {}));
    TEST_REQUIRE(branch && branch->ref == "flm_1.0.16" && !branch->pinned);
    TEST_REQUIRE(!hf_source(Entry("https://www.modelscope.cn/models/" + kRepo, {})));
    TEST_REQUIRE(!hf_source(Entry("https://huggingface.co/" + kRepo + "/tree/main", {})));

    nlohmann::json entry = Entry("https://huggingface.co/" + kRepo + "/resolve/" + kPin, {"config.json"});
    TEST_REQUIRE(tracks_updates(entry));
    for (const auto& [key, value] : std::vector<std::pair<std::string, nlohmann::json>>{
             {"backend", "flm"}, {"local", true}, {"base_model", "other:1b"}, {"preferred_source", {{"url", "x"}}},
             {"url", "https://example.com/x"}}) {
        nlohmann::json other = entry;
        other[key] = value;
        TEST_REQUIRE(!tracks_updates(other));
    }
    // Most oga-hipep entries take config.json from the upstream model's repo: they are followed too.
    entry["file_sources"] = {{"config.json", {{"url", "https://huggingface.co/upstream/Model"}, {"revision", kPin}}}};
    TEST_REQUIRE(tracks_updates(entry));
}

void TestFilesOfAnotherRepoStayAsTheCatalogNamesThem() {
    // config.json comes from the upstream model's repo at a fixed commit (file_sources). The entry's own
    // repo has none, or one of its own: neither is a difference, and an update leaves the installed one.
    const nlohmann::json sources = {
        {"config.json", {{"url", "https://huggingface.co/upstream/Model"}, {"revision", std::string(40, 'd')}}}};
    for (const bool repo_has_its_own : {false, true}) {
        Fixture fixture;
        fixture.entry["file_sources"] = sources;
        if (repo_has_its_own) fixture.head["config.json"] = "{\"not\":\"the upstream one\"}";
        else fixture.head.erase("config.json");
        TEST_REQUIRE(fixture.Compare().status == Status::UpToDate);

        fixture.head["model.onnx.data"] = "weights-2";
        const Check available = fixture.Compare();
        TEST_REQUIRE(available.status == Status::UpdateAvailable);
        TEST_REQUIRE((available.changed == std::vector<std::string>{"model.onnx.data"}));
        TEST_REQUIRE(available.added.empty() && available.removed.empty());

        TEST_REQUIRE(apply(available, fixture.dir, /*force=*/true, fixture.Tooling()).ok);
        TEST_REQUIRE((fixture.downloaded == std::vector<std::string>{"model.onnx", "model.onnx.data"}));
        TEST_REQUIRE(Read(fixture.dir / "config.json") == "{\"a\":1}");

        // The record keeps config.json with the hash it was installed with, so a pull verifies it as before.
        const auto record = read_record(fixture.dir);
        TEST_REQUIRE(record && record->file_sources == sources);
        TEST_REQUIRE((record->files == std::vector<std::string>{"config.json", "model.onnx", "model.onnx.data"}));
        TEST_REQUIRE(same_contents(record->listing.at("config.json"),
                                   listing_of(Records(fixture.pinned)).at("config.json")));
        TEST_REQUIRE(overrides_catalog(*record, fixture.entry));
        const nlohmann::json installed = with_record(fixture.entry, *record);
        TEST_REQUIRE(installed.at("file_sources") == sources);
        TEST_REQUIRE(fixture.Compare().status == Status::UpToDate);

        // A release that names another commit for config.json: the catalog again.
        nlohmann::json repinned = fixture.entry;
        repinned["file_sources"]["config.json"]["revision"] = std::string(40, 'e');
        TEST_REQUIRE(!overrides_catalog(*record, repinned));
    }
}

void TestRevisionListing() {
    Files files = {{"config.json", "{}"}, {"model.onnx.data", "weights"}, {"../outside", "x"},
                   {".flm-update/files/config.json", "x"}, {".flm-model-revision.json", "x"}};
    const Revision revision = parse_revision(RevisionBody(kHead, files).dump());
    TEST_REQUIRE(revision.sha == kHead);
    // Only paths inside the model folder that are not flm's own.
    TEST_REQUIRE(revision.files.size() == 2);
    TEST_REQUIRE(revision.files.at("model.onnx.data").sha256 == Hash("weights", 's'));
    TEST_REQUIRE(revision.files.at("config.json").sha256.empty());
    TEST_REQUIRE(revision.files.at("config.json").oid == Hash("{}", 'g'));

    RequireContains(RequireThrows([] { parse_revision("<html>"); }), "JSON");
    RequireContains(RequireThrows([] { parse_revision(R"({"sha":"main","siblings":[]})"); }), "revision");
    RequireContains(RequireThrows([] {
        parse_revision(nlohmann::json{{"sha", kHead}, {"siblings", {{{"rfilename", "a.bin"}, {"size", 1}}}}}.dump());
    }), "without a hash");
}

void TestVersionsAndRuntimeCompatibility() {
    TEST_REQUIRE((parse_version("0.5.4") == Version{0, 5, 4}));
    TEST_REQUIRE(version_text(*parse_version("10.0.12")) == "10.0.12");
    for (const char* bad : {"", "0.5", "0.5.4.0", "0.5.x", "v0.5.4", "0..4"}) TEST_REQUIRE(!parse_version(bad));
    TEST_REQUIRE((Version{0, 5, 10} > Version{0, 5, 9}));
    TEST_REQUIRE((Version{0, 6, 0} > Version{0, 5, 9}));

    TEST_REQUIRE((hipep_minimum(RuntimeCompatibility("0.5.5")) == Version{0, 5, 5}));
    TEST_REQUIRE(!hipep_minimum(R"({"schema_version":1,"runtimes":{"other":{"min_version":"1.0.0"}}})"));
    RequireContains(RequireThrows([] { hipep_minimum(R"({"schema_version":2,"runtimes":{}})"); }), "schema_version");
    RequireContains(RequireThrows([] { hipep_minimum(R"({"schema_version":1,"runtimes":{"hip-ep":{}}})"); }),
                    "min_version");
}

void TestRecord() {
    Fixture fixture;
    TEST_REQUIRE(!read_record(fixture.dir));
    Files head = fixture.pinned;
    head["model.onnx.data"] = "weights-2";
    head["runtime_compatibility.json"] = RuntimeCompatibility("0.5.4");
    const Record written{kRepo, kHead, kPin,
                         {"config.json", "model.onnx", "model.onnx.data", "runtime_compatibility.json"},
                         listing_of(Records(head))};
    write_record(fixture.dir, written);
    const auto record = read_record(fixture.dir);
    TEST_REQUIRE(record && record->repo == kRepo && record->revision == kHead && record->catalog_revision == kPin);
    TEST_REQUIRE(record->files == written.files);
    TEST_REQUIRE(same_contents(record->listing.at("model.onnx.data"), written.listing.at("model.onnx.data")));

    // The record describes the installed files while the catalog names what it named.
    TEST_REQUIRE(overrides_catalog(*record, fixture.entry));
    const nlohmann::json installed = with_record(fixture.entry, *record);
    TEST_REQUIRE(installed.at("url") == "https://huggingface.co/" + kRepo + "/resolve/" + kHead);
    TEST_REQUIRE(installed.at("files").size() == 4);
    bool found = false;
    for (const auto& file : installed.at("file_records")) {
        if (file.at("path") != "model.onnx.data") continue;
        found = true;
        TEST_REQUIRE(file.at("lfs").at("oid") == Hash("weights-2", 's'));
        TEST_REQUIRE(file.at("size") == 9);
    }
    TEST_REQUIRE(found);

    // A release that pins another commit, another repo, or loads a file the record lacks: the catalog again.
    nlohmann::json repinned = fixture.entry;
    repinned["url"] = "https://huggingface.co/" + kRepo + "/resolve/" + std::string(40, 'c');
    TEST_REQUIRE(!overrides_catalog(*record, repinned));
    nlohmann::json moved = fixture.entry;
    moved["url"] = "https://huggingface.co/amd/Other/resolve/" + kPin;
    TEST_REQUIRE(!overrides_catalog(*record, moved));
    nlohmann::json more = fixture.entry;
    more["files"].push_back("tokenizer.json");
    TEST_REQUIRE(!overrides_catalog(*record, more));

    // A record that cannot be read is no record.
    Write(fixture.dir / kRecordFile, "{\"schema\":\"flm-model-revision/v1\"");
    TEST_REQUIRE(!read_record(fixture.dir));
}

void TestSameRevisionIsUpToDate() {
    Fixture fixture;
    fixture.entry["url"] = "https://huggingface.co/" + kRepo + "/resolve/" + kHead;
    const Check same = fixture.Compare();
    TEST_REQUIRE(same.status == Status::UpToDate && same.note.empty());
    TEST_REQUIRE(fixture.fetched.size() == 1);
    RequireContains(describe(same), "up to date");
}

void TestFilesThatAreNotInstalledAreNoUpdate() {
    // Documentation, and a file of the installed revision that the catalog leaves out.
    Fixture fixture;
    fixture.head["README.md"] = "readme 2";
    fixture.head[".gitattributes"] = "* text";
    fixture.head["model_config.json"] = "{\"v\":2}";
    const Check docs = fixture.Compare();
    TEST_REQUIRE(docs.status == Status::UpToDate);
    TEST_REQUIRE(docs.changed.empty() && docs.added.empty());

    // With a real change beside them, they are still not fetched.
    fixture.head["config.json"] = "{\"a\":2}";
    const Check changed = fixture.Compare();
    TEST_REQUIRE(changed.status == Status::UpdateAvailable);
    TEST_REQUIRE((changed.changed == std::vector<std::string>{"config.json"}) && changed.added.empty());
}

void TestChangedFilesWithoutRuntimeCompatibility() {
    Fixture fixture;
    fixture.head["model.onnx.data"] = "weights-22";
    fixture.head["model.onnx"] = "graph2";
    fixture.head["README.md"] = "readme 2";
    const Check changed = fixture.Compare();
    TEST_REQUIRE(changed.status == Status::UpdateAvailable);
    TEST_REQUIRE((changed.changed == std::vector<std::string>{"model.onnx", "model.onnx.data"}));
    TEST_REQUIRE(changed.added.empty() && changed.removed.empty());
    TEST_REQUIRE(changed.download_bytes == 16);
    TEST_REQUIRE(!changed.recorded && changed.installed_revision == kPin && changed.remote.sha == kHead);
    TEST_REQUIRE(!changed.required_hipep);
    // Only the revision was asked for: there is no runtime_compatibility.json to read.
    TEST_REQUIRE(fixture.fetched.size() == 1);
    RequireContains(describe(changed), "flm pull model-oga-hipep:1b --update");
    const auto json = to_json(changed);
    TEST_REQUIRE(json.at("status") == "update_available");
    TEST_REQUIRE(json.at("command") == "flm pull model-oga-hipep:1b --update");
    TEST_REQUIRE(json.at("remote_revision") == kHead);

    // No build without the oga-hipep backend lists these models, but the answer is the same.
    Fixture no_runtime;
    no_runtime.head["model.onnx.data"] = "weights-22";
    TEST_REQUIRE(no_runtime.Compare("").status == Status::UpdateAvailable);
}

void TestRuntimeCompatibilityGatesTheUpdate() {
    // Both must hold: the files differ, and this FastFlowLM's hip-ep is at least min_version.
    for (const auto& [min_version, hipep, offered] : std::vector<std::tuple<const char*, const char*, bool>>{
             {"0.5.5", "0.5.4", false}, {"0.5.4", "0.5.4", true}, {"0.5.3", "0.5.4", true},
             {"0.6.0", "0.5.9", false}, {"0.5.10", "0.5.9", false}, {"0.5.5", "", false}}) {
        Fixture fixture;
        fixture.head["model.onnx.data"] = "weights-2";
        fixture.head["runtime_compatibility.json"] = RuntimeCompatibility(min_version);
        const Check gated = fixture.Compare(hipep);
        TEST_REQUIRE(gated.status == (offered ? Status::UpdateAvailable : Status::UpToDate));
        TEST_REQUIRE(gated.required_hipep == parse_version(min_version));
        if (offered) {
            TEST_REQUIRE((gated.added == std::vector<std::string>{"runtime_compatibility.json"}));
            TEST_REQUIRE((gated.changed == std::vector<std::string>{"model.onnx.data"}));
        } else {
            RequireContains(gated.note, std::string("need hip-ep ") + min_version);
            RequireContains(describe(gated), "up to date: newer files on Hugging Face");
            TEST_REQUIRE(!to_json(gated).contains("command"));
        }
    }

    // Unchanged files and a runtime_compatibility.json this hip-ep satisfies: nothing differs but that file.
    Fixture only_added;
    only_added.head["runtime_compatibility.json"] = RuntimeCompatibility("0.5.4");
    const Check added = only_added.Compare();
    TEST_REQUIRE(added.status == Status::UpdateAvailable && added.changed.empty() && added.added.size() == 1);

    // One that cannot be loaded is not offered.
    Fixture malformed;
    malformed.head["model.onnx.data"] = "weights-2";
    malformed.head["runtime_compatibility.json"] = R"({"schema_version":1,"runtimes":{"hip-ep":{"min_version":5}}})";
    const Check refused = malformed.Compare();
    TEST_REQUIRE(refused.status == Status::UpToDate);
    RequireContains(refused.note, "cannot be loaded");
}

void TestNewerFilesThatLackALoadedFileAreNotOffered() {
    Fixture fixture;
    fixture.head.erase("model.onnx");
    fixture.head["model.onnx.data"] = "weights-2";
    const Check lost = fixture.Compare();
    TEST_REQUIRE(lost.status == Status::UpToDate);
    RequireContains(lost.note, "have no model.onnx");
}

void TestHubOutOfReachIsUnknown() {
    Fixture fixture;
    fixture.hub_answers = false;
    const Check unknown = fixture.Compare();
    TEST_REQUIRE(unknown.status == Status::Unknown);
    RequireContains(describe(unknown), "not checked: Could not connect to server");
    TEST_REQUIRE(to_json(unknown).at("status") == "unknown");

    Fixture private_repo;
    const Check denied = check("model-oga-hipep:1b", private_repo.entry, Records(private_repo.pinned), private_repo.dir,
                               parse_version("0.5.4"), [](const std::string&, bool) {
                                   return download_utils::HttpResponse{401, R"({"error":"Invalid username or password."})", {}};
                               });
    TEST_REQUIRE(denied.status == Status::Unknown);
    RequireContains(denied.note, "HTTP 401");
    RequireContains(denied.note, "use_hf_token");
}

void TestUpdateFetchesOnlyWhatDiffers() {
    Fixture fixture;
    fixture.head["model.onnx.data"] = "weights-2";
    fixture.head["genai_config.json"] = "{\"new\":1}";
    fixture.head["README.md"] = "readme 2";
    fixture.head.erase("model.onnx");
    fixture.entry["files"] = {"config.json", "model.onnx.data"};
    // model.onnx was installed by an earlier update, which the record says.
    write_record(fixture.dir, {kRepo, kPin, kPin, {"config.json", "model.onnx", "model.onnx.data"},
                               listing_of(Records(fixture.pinned))});
    const Check available = fixture.Compare();
    TEST_REQUIRE(available.status == Status::UpdateAvailable && available.recorded);
    TEST_REQUIRE((available.removed == std::vector<std::string>{"model.onnx"}));

    const Applied applied = apply(available, fixture.dir, /*force=*/false, fixture.Tooling());
    TEST_REQUIRE(applied.ok);
    TEST_REQUIRE((fixture.downloaded == std::vector<std::string>{"genai_config.json", "model.onnx.data"}));
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-2");
    TEST_REQUIRE(Read(fixture.dir / "genai_config.json") == "{\"new\":1}");
    TEST_REQUIRE(Read(fixture.dir / "config.json") == "{\"a\":1}");
    TEST_REQUIRE(!fs::exists(fixture.dir / "model.onnx"));
    TEST_REQUIRE(!fs::exists(fixture.dir / "README.md"));
    TEST_REQUIRE(!fs::exists(fixture.dir / kStagingFolder));

    const auto record = read_record(fixture.dir);
    TEST_REQUIRE(record && record->revision == kHead && record->catalog_revision == kPin);
    TEST_REQUIRE((record->files == std::vector<std::string>{"config.json", "genai_config.json", "model.onnx.data"}));
    TEST_REQUIRE(overrides_catalog(*record, fixture.entry));
    // The next check compares with what is now installed.
    TEST_REQUIRE(fixture.Compare().status == Status::UpToDate);
}

void TestInterruptedUpdateLeavesTheModelAndResumes() {
    Fixture fixture;
    fixture.head["model.onnx.data"] = "weights-2";
    fixture.head["config.json"] = "{\"a\":2}";
    const Check available = fixture.Compare();
    fixture.downloads_fail = true;
    const Applied failed = apply(available, fixture.dir, false, fixture.Tooling());
    TEST_REQUIRE(!failed.ok);
    RequireContains(failed.error, "run the command again");
    // Nothing installed changed, and the file that did arrive is kept for the next run.
    TEST_REQUIRE(Read(fixture.dir / "config.json") == "{\"a\":1}");
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-1");
    TEST_REQUIRE(!read_record(fixture.dir));
    TEST_REQUIRE(Read(fs::path(fixture.dir) / kStagingFolder / "files" / "config.json") == "{\"a\":2}");

    fixture.downloads_fail = false;
    fixture.downloaded.clear();
    const Applied resumed = apply(available, fixture.dir, false, fixture.Tooling());
    TEST_REQUIRE(resumed.ok);
    TEST_REQUIRE((fixture.downloaded == std::vector<std::string>{"model.onnx.data"}));
    TEST_REQUIRE(Read(fixture.dir / "config.json") == "{\"a\":2}");
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-2");
    TEST_REQUIRE(!fs::exists(fixture.dir / kStagingFolder));

    // Files staged for another revision are not used.
    Fixture stale;
    stale.head["config.json"] = "{\"a\":2}";
    Write(stale.dir / kStagingFolder / "revision", std::string(40, 'c'));
    Write(stale.dir / kStagingFolder / "files" / "config.json", "{\"a\":9}");
    TEST_REQUIRE(apply(stale.Compare(), stale.dir, false, stale.Tooling()).ok);
    TEST_REQUIRE(Read(stale.dir / "config.json") == "{\"a\":2}");
}

void TestForceAndUnrecordedFiles() {
    // --force fetches every file of the revision.
    Fixture forced;
    forced.head["model.onnx.data"] = "weights-2";
    TEST_REQUIRE(apply(forced.Compare(), forced.dir, /*force=*/true, forced.Tooling()).ok);
    TEST_REQUIRE((forced.downloaded == std::vector<std::string>{"config.json", "model.onnx", "model.onnx.data"}));

    // Without a record the files that stay are hashed, so one that is not the catalog's is replaced too.
    Fixture edited;
    edited.head["model.onnx.data"] = "weights-2";
    Write(edited.dir / "model.onnx", "edited");
    TEST_REQUIRE(apply(edited.Compare(), edited.dir, false, edited.Tooling()).ok);
    TEST_REQUIRE((edited.downloaded == std::vector<std::string>{"model.onnx", "model.onnx.data"}));
    TEST_REQUIRE(Read(edited.dir / "model.onnx") == "graph");

    // A file that is already the newer one (put there by hand) is not downloaded.
    Fixture present;
    present.head["runtime_compatibility.json"] = RuntimeCompatibility("0.5.4");
    Write(present.dir / "runtime_compatibility.json", RuntimeCompatibility("0.5.4"));
    const Applied applied = apply(present.Compare(), present.dir, false, present.Tooling());
    TEST_REQUIRE(applied.ok && present.downloaded.empty());
    TEST_REQUIRE(read_record(present.dir)->files.size() == 4);
}

void TestUpdateNeedsRoomBesideTheInstalledFiles() {
    Fixture fixture;
    fixture.head["model.onnx.data"] = "weights-2";
    fixture.free_space = 1024;
    const Applied applied = apply(fixture.Compare(), fixture.dir, false, fixture.Tooling());
    TEST_REQUIRE(!applied.ok && fixture.downloaded.empty());
    RequireContains(applied.error, "free in");
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-1");

    Fixture up_to_date;
    TEST_REQUIRE(!apply(up_to_date.Compare(), up_to_date.dir, false, up_to_date.Tooling()).ok);
}

}  // namespace

int main() {
    RunTest(TestSourceOfAnEntry, "TestSourceOfAnEntry");
    RunTest(TestRevisionListing, "TestRevisionListing");
    RunTest(TestVersionsAndRuntimeCompatibility, "TestVersionsAndRuntimeCompatibility");
    RunTest(TestRecord, "TestRecord");
    RunTest(TestSameRevisionIsUpToDate, "TestSameRevisionIsUpToDate");
    RunTest(TestFilesThatAreNotInstalledAreNoUpdate, "TestFilesThatAreNotInstalledAreNoUpdate");
    RunTest(TestFilesOfAnotherRepoStayAsTheCatalogNamesThem, "TestFilesOfAnotherRepoStayAsTheCatalogNamesThem");
    RunTest(TestChangedFilesWithoutRuntimeCompatibility, "TestChangedFilesWithoutRuntimeCompatibility");
    RunTest(TestRuntimeCompatibilityGatesTheUpdate, "TestRuntimeCompatibilityGatesTheUpdate");
    RunTest(TestNewerFilesThatLackALoadedFileAreNotOffered, "TestNewerFilesThatLackALoadedFileAreNotOffered");
    RunTest(TestHubOutOfReachIsUnknown, "TestHubOutOfReachIsUnknown");
    RunTest(TestUpdateFetchesOnlyWhatDiffers, "TestUpdateFetchesOnlyWhatDiffers");
    RunTest(TestInterruptedUpdateLeavesTheModelAndResumes, "TestInterruptedUpdateLeavesTheModelAndResumes");
    RunTest(TestForceAndUnrecordedFiles, "TestForceAndUnrecordedFiles");
    RunTest(TestUpdateNeedsRoomBesideTheInstalledFiles, "TestUpdateNeedsRoomBesideTheInstalledFiles");
    return 0;
}
