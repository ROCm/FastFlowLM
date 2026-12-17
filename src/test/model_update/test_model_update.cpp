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
    long pinned_status = 200;              // the Hub's answer when asked for the pinned revision; 0 is none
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
            if (url == revision_api_url(kRepo, kPin)) {
                if (pinned_status == 200) return {200, RevisionBody(kPin, pinned).dump(), {}};
                if (pinned_status == 0) return {0, {}, "Timeout was reached"};
                return {pinned_status, R"({"error":"Revision not found"})", {}};
            }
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

    /// \brief the entry's records in model_info.json: those of the files it installs, no others
    nlohmann::json CatalogRecords() const {
        Files installed;
        for (const auto& file : entry.at("files")) {
            installed[file.get<std::string>()] = pinned.at(file.get<std::string>());
        }
        return Records(installed);
    }

    Check Compare(const std::string& hipep = "0.5.4") {
        return check("model-oga-hipep:1b", entry, CatalogRecords(), dir, parse_version(hipep), Hub());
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

    // Nor a name that is flm's own, or another file, to a file system that ignores case or to Windows.
    Files aliases = {{"model.onnx", "graph"}, {"console.json", "{}"}, {"sub/com10.bin", "x"}};
    for (const char* path : {".FLM-UPDATE/files/config.json", ".Flm-Model-Revision.json", ".flm-anything",
                             "config.json.", "config.json ", "sub./model.onnx", "sub /model.onnx", "NUL", "aux.txt",
                             "sub/COM1", "lpt9.onnx.data", "con .json"}) {
        aliases[path] = "x";
    }
    const Revision kept = parse_revision(RevisionBody(kHead, aliases).dump());
    TEST_REQUIRE(kept.files.size() == 3);
    TEST_REQUIRE(kept.files.count("model.onnx") && kept.files.count("console.json") && kept.files.count("sub/com10.bin"));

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
    // Only an update's record says that it lists the revision whole.
    TEST_REQUIRE(!record->complete);
    Record whole = written;
    whole.complete = true;
    write_record(fixture.dir, whole);
    TEST_REQUIRE(read_record(fixture.dir)->complete);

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

    // Nor is one that has no hash for a file it names: the file could not be verified against it.
    write_record(fixture.dir, written);
    nlohmann::json hashless = nlohmann::json::parse(Read(fixture.dir / kRecordFile));
    for (auto& file : hashless.at("records")) {
        if (file.at("path") == "config.json") file.erase("oid");
    }
    Write(fixture.dir / kRecordFile, hashless.dump());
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

    // A file the installed revision did not have is new, whether the catalog names it or not.
    fixture.head["extra.onnx.data"] = "more weights";
    const Check added = fixture.Compare();
    TEST_REQUIRE((added.added == std::vector<std::string>{"extra.onnx.data"}));
    TEST_REQUIRE((added.changed == std::vector<std::string>{"config.json"}));
    // The installed revision was asked for: the catalog lists only the files it installs.
    TEST_REQUIRE(fixture.fetched.back() == revision_api_url(kRepo, kPin));

    // A record a pull wrote lists no more than the catalog, so the Hub is asked then too.
    write_record(fixture.dir, {kRepo, kPin, kPin, fixture.entry.at("files"), listing_of(fixture.CatalogRecords())});
    const Check recorded = fixture.Compare();
    TEST_REQUIRE(recorded.recorded && (recorded.added == std::vector<std::string>{"extra.onnx.data"}));
    TEST_REQUIRE(fixture.fetched.back() == revision_api_url(kRepo, kPin));
    // An update's record lists its revision whole: one request.
    Record whole{kRepo, kPin, kPin, fixture.entry.at("files"), listing_of(Records(fixture.pinned))};
    whole.complete = true;
    write_record(fixture.dir, whole);
    fixture.fetched.clear();
    TEST_REQUIRE((fixture.Compare().added == std::vector<std::string>{"extra.onnx.data"}));
    TEST_REQUIRE(fixture.fetched.size() == 1);
    fs::remove(fixture.dir / kRecordFile);

    // The Hub no longer has the installed revision: only runtime_compatibility.json can be told to be new.
    fixture.pinned_status = 404;
    fixture.head["runtime_compatibility.json"] = RuntimeCompatibility("0.5.4");
    const Check unknown_before = fixture.Compare();
    TEST_REQUIRE(unknown_before.status == Status::UpdateAvailable);
    TEST_REQUIRE((unknown_before.added == std::vector<std::string>{"runtime_compatibility.json"}));
    TEST_REQUIRE((unknown_before.changed == std::vector<std::string>{"config.json"}));
    // The update says which files it leaves out for that reason, and why.
    RequireContains(unknown_before.note, "extra.onnx.data, model_config.json not fetched");
    RequireContains(describe(unknown_before), "Hugging Face no longer has the installed revision aaaaaaaa; run `flm pull");
    TEST_REQUIRE(to_json(unknown_before).at("note") == unknown_before.note);
    TEST_REQUIRE(added.note.empty() && to_json(added).at("note").is_null());

    // It did not answer: nothing is offered on a guess.
    for (const long status : {0L, 503L}) {
        fixture.pinned_status = status;
        const Check unanswered = fixture.Compare();
        TEST_REQUIRE(unanswered.status == Status::Unknown);
        RequireContains(describe(unanswered), "not checked: could not read the installed revision aaaaaaaa");
    }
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
    // The newest revision and the installed one were asked for: there is no runtime_compatibility.json to read.
    TEST_REQUIRE(fixture.fetched.size() == 2);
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
    const Check denied = check("model-oga-hipep:1b", private_repo.entry, private_repo.CatalogRecords(), private_repo.dir,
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

    // Nor is a staged file that is not the revision's, whatever its size: it is fetched again.
    Fixture tampered;
    tampered.head["config.json"] = "{\"a\":2}";
    Write(tampered.dir / kStagingFolder / "revision", kHead);
    Write(tampered.dir / kStagingFolder / "files" / "config.json", "{\"a\":9}");
    TEST_REQUIRE(apply(tampered.Compare(), tampered.dir, false, tampered.Tooling()).ok);
    TEST_REQUIRE((tampered.downloaded == std::vector<std::string>{"config.json"}));
    TEST_REQUIRE(Read(tampered.dir / "config.json") == "{\"a\":2}");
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

void TestARecordTheCatalogOvertookIsPassedOver() {
    // A FastFlowLM release names another commit for config.json (file_sources) than the one the record was
    // written for. The record's hash of config.json is of the old file: it must not be carried into a record
    // that names the new source.
    const auto sources = [](char revision) {
        return nlohmann::json{
            {"config.json", {{"url", "https://huggingface.co/upstream/Model"}, {"revision", std::string(40, revision)}}}};
    };
    const std::string old_config = "{\"upstream\":\"old\"}";
    Fixture fixture;
    fixture.entry["file_sources"] = sources('e');
    Listing recorded = listing_of(fixture.CatalogRecords());
    recorded["config.json"] = FileInfo{old_config.size(), Hash(old_config, 'g'), {}};
    write_record(fixture.dir, {kRepo, kPin, kPin, fixture.entry.at("files"), recorded, sources('d')});
    Write(fixture.dir / "config.json", old_config);
    TEST_REQUIRE(!overrides_catalog(*read_record(fixture.dir), fixture.entry));

    fixture.head["model.onnx.data"] = "weights-2";
    const Check available = fixture.Compare();
    TEST_REQUIRE(available.status == Status::UpdateAvailable && !available.recorded);
    TEST_REQUIRE(available.installed_revision == kPin);
    const FileInfo catalog_config = listing_of(fixture.CatalogRecords()).at("config.json");
    TEST_REQUIRE(same_contents(available.foreign.at("config.json"), catalog_config));

    // The installed config.json is not the one the release names: the update leaves everything, record included.
    const Applied refused = apply(available, fixture.dir, false, fixture.Tooling());
    TEST_REQUIRE(!refused.ok && fixture.downloaded.empty());
    RequireContains(refused.error, "run `flm pull model-oga-hipep:1b` first");
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-1");
    TEST_REQUIRE(!overrides_catalog(*read_record(fixture.dir), fixture.entry));

    // Once a pull has installed it, the update's record has the hash the catalog gives for the new source.
    Write(fixture.dir / "config.json", fixture.pinned.at("config.json"));
    TEST_REQUIRE(apply(fixture.Compare(), fixture.dir, false, fixture.Tooling()).ok);
    const auto record = read_record(fixture.dir);
    TEST_REQUIRE(record && record->revision == kHead && record->complete && record->file_sources == sources('e'));
    TEST_REQUIRE(overrides_catalog(*record, fixture.entry));
    TEST_REQUIRE(same_contents(record->listing.at("config.json"), catalog_config));
    TEST_REQUIRE(Read(fixture.dir / "config.json") == fixture.pinned.at("config.json"));

    // A release that pins another commit of the repo itself: its revision is the installed one, not the record's.
    Fixture repinned;
    write_record(repinned.dir, {kRepo, std::string(40, 'c'), std::string(40, 'c'), repinned.entry.at("files"),
                                listing_of(repinned.CatalogRecords())});
    repinned.head["model.onnx.data"] = "weights-2";
    const Check moved = repinned.Compare();
    TEST_REQUIRE(!moved.recorded && moved.installed_revision == kPin);
}

void TestAFileThatCannotBeReplacedLeavesTheModelAsItWas() {
    Fixture fixture;
    fixture.head["model.onnx.data"] = "weights-2";
    fixture.head["sub/extra.bin"] = "x";
    // A file where the new file's folder would be: the second file of the swap cannot be put in place.
    Write(fixture.dir / "sub", "not a folder");
    const Check available = fixture.Compare();
    TEST_REQUIRE((available.changed == std::vector<std::string>{"model.onnx.data"}));
    TEST_REQUIRE((available.added == std::vector<std::string>{"sub/extra.bin"}));

    const fs::path stage = fixture.dir / kStagingFolder;
    const Applied failed = apply(available, fixture.dir, false, fixture.Tooling());
    TEST_REQUIRE(!failed.ok && failed.fetched.empty());
    RequireContains(failed.error, "The 1 file(s) already replaced were put back");
    RequireContains(failed.error, "the model is as it was");
    RequireContains(failed.error, "kept in " + stage.string());
    // The weights, replaced first, are the installed ones again; nothing says the model is another revision.
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-1");
    TEST_REQUIRE(Read(fixture.dir / "sub") == "not a folder");
    TEST_REQUIRE(!read_record(fixture.dir));
    // The new files are staged again, and nothing of the swap is left.
    TEST_REQUIRE(Read(stage / "files" / "model.onnx.data") == "weights-2");
    TEST_REQUIRE(Read(stage / "files" / "sub" / "extra.bin") == "x");
    TEST_REQUIRE(!fs::exists(stage / "old") && !fs::exists(stage / "swap"));

    // With the obstacle gone the same command completes, and downloads nothing again.
    fs::remove(fixture.dir / "sub");
    fixture.downloaded.clear();
    const Applied resumed = apply(available, fixture.dir, false, fixture.Tooling());
    TEST_REQUIRE(resumed.ok && fixture.downloaded.empty() && resumed.fetched.size() == 2);
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-2");
    TEST_REQUIRE(Read(fixture.dir / "sub" / "extra.bin") == "x");
    TEST_REQUIRE(read_record(fixture.dir)->revision == kHead);
    TEST_REQUIRE(!fs::exists(stage));
}

void TestASwapTheProcessWasKilledInIsTakenBack() {
    // What a killed update leaves: the journal of the files it was putting in place, the installed ones it
    // had moved to old/, and no record of the new revision.
    Fixture fixture;
    const fs::path stage = fixture.dir / kStagingFolder;
    const std::string compatibility = RuntimeCompatibility("0.5.4");
    Write(stage / "revision", kHead);
    Write(stage / "swap", "model.onnx.data\nruntime_compatibility.json\nconfig.json\nmodel.onnx\n");
    // model.onnx.data: replaced.
    Write(stage / "old" / "model.onnx.data", "weights-1");
    Write(fixture.dir / "model.onnx.data", "weights-2");
    // runtime_compatibility.json, which the model did not have: put in place.
    Write(fixture.dir / "runtime_compatibility.json", compatibility);
    // config.json: moved out of the way, the new one not yet in.
    fs::rename(fixture.dir / "config.json", stage / "old" / "config.json");
    Write(stage / "files" / "config.json", "{\"a\":2}");
    // model.onnx: its turn never came.
    Write(stage / "files" / "model.onnx", "graph2");

    TEST_REQUIRE(recover(fixture.dir).empty());
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-1");
    TEST_REQUIRE(Read(fixture.dir / "config.json") == "{\"a\":1}");
    TEST_REQUIRE(Read(fixture.dir / "model.onnx") == "graph");
    TEST_REQUIRE(!fs::exists(fixture.dir / "runtime_compatibility.json"));
    // The new files are staged for the next run.
    TEST_REQUIRE(Read(stage / "files" / "model.onnx.data") == "weights-2");
    TEST_REQUIRE(Read(stage / "files" / "runtime_compatibility.json") == compatibility);
    TEST_REQUIRE(Read(stage / "files" / "config.json") == "{\"a\":2}");
    TEST_REQUIRE(!fs::exists(stage / "old") && !fs::exists(stage / "swap"));
    // Nothing more to take back.
    TEST_REQUIRE(recover(fixture.dir).empty());
    TEST_REQUIRE(Read(fixture.dir / "model.onnx.data") == "weights-1");

    // Killed after the record was written: the swap was whole, and only its leftovers go.
    Fixture done;
    const fs::path left = done.dir / kStagingFolder;
    Write(done.dir / "model.onnx.data", "weights-2");
    Files head = done.pinned;
    head["model.onnx.data"] = "weights-2";
    write_record(done.dir, {kRepo, kHead, kPin, done.entry.at("files"), listing_of(Records(head))});
    Write(left / "revision", kHead);
    Write(left / "swap", "model.onnx.data\n");
    Write(left / "old" / "model.onnx.data", "weights-1");
    TEST_REQUIRE(recover(done.dir).empty());
    TEST_REQUIRE(Read(done.dir / "model.onnx.data") == "weights-2");
    TEST_REQUIRE(!fs::exists(left));

    // A record can name the staged revision before the swap begins: one the catalog has overtaken, which the
    // pull before the update left as it was. With a new file still staged the swap was not whole, whatever
    // the record names, and the installed files in old/ go back.
    Fixture stale;
    const fs::path half = stale.dir / kStagingFolder;
    write_record(stale.dir, {kRepo, kHead, std::string(40, 'c'), stale.entry.at("files"), listing_of(Records(head))});
    Write(half / "revision", kHead);
    Write(half / "swap", "model.onnx.data\nmodel.onnx\n");
    Write(half / "old" / "model.onnx.data", "weights-1");
    Write(stale.dir / "model.onnx.data", "weights-2");
    fs::rename(stale.dir / "model.onnx", half / "old" / "model.onnx");
    Write(half / "files" / "model.onnx", "graph2");
    TEST_REQUIRE(recover(stale.dir).empty());
    TEST_REQUIRE(Read(stale.dir / "model.onnx") == "graph");
    TEST_REQUIRE(Read(stale.dir / "model.onnx.data") == "weights-1");
    TEST_REQUIRE(Read(half / "files" / "model.onnx.data") == "weights-2");
    TEST_REQUIRE(!fs::exists(half / "old") && !fs::exists(half / "swap"));

    // An installed file that cannot go back stays in old/, and the message says to keep the folder.
    Fixture stuck;
    const fs::path held = stuck.dir / kStagingFolder;
    Write(held / "revision", kHead);
    Write(held / "swap", "sub/extra.bin\n");
    Write(held / "old" / "sub" / "extra.bin", "installed");
    Write(stuck.dir / "sub", "not a folder");
    const std::string error = recover(stuck.dir);
    RequireContains(error, "sub/extra.bin could not be put back");
    RequireContains(error, "Do not delete that folder");
    TEST_REQUIRE(Read(held / "old" / "sub" / "extra.bin") == "installed");
    TEST_REQUIRE(fs::exists(held / "swap"));
    // Once it can, it does.
    fs::remove(stuck.dir / "sub");
    TEST_REQUIRE(recover(stuck.dir).empty());
    TEST_REQUIRE(Read(stuck.dir / "sub" / "extra.bin") == "installed");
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
    RunTest(TestARecordTheCatalogOvertookIsPassedOver, "TestARecordTheCatalogOvertookIsPassedOver");
    RunTest(TestAFileThatCannotBeReplacedLeavesTheModelAsItWas, "TestAFileThatCannotBeReplacedLeavesTheModelAsItWas");
    RunTest(TestASwapTheProcessWasKilledInIsTakenBack, "TestASwapTheProcessWasKilledInIsTakenBack");
    RunTest(TestUpdateNeedsRoomBesideTheInstalledFiles, "TestUpdateNeedsRoomBesideTheInstalledFiles");
    return 0;
}
