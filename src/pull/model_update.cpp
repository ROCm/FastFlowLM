/*!
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file model_update.cpp
 * \brief Compare an installed oga-hipep model with the newest revision of its Hugging
 *        Face repo, and move to it.
 */
#include "model_update.hpp"
#include "AutoModel/backend_contract.hpp"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace flm::model_update {
namespace {

constexpr std::string_view kHub = "https://huggingface.co/";
constexpr const char* kTrackedBranch = "main";
constexpr const char* kRecordSchema = "flm-model-revision/v1";
constexpr std::uint64_t kSpaceMargin = 64ULL * 1024 * 1024;
/// what the names of flm's own files in a model folder start with (kRecordFile, kStagingFolder)
constexpr const char* kOwnPrefix = ".flm-";
// In kStagingFolder:
constexpr const char* kStageRevision = "revision";  ///< the commit the staged files are
constexpr const char* kStagedFiles = "files";       ///< the new files, downloaded and verified
constexpr const char* kOldFiles = "old";            ///< the installed files a swap moved out of the way
constexpr const char* kSwapJournal = "swap";        ///< the files a swap puts in place, a path a line

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return text;
}

bool is_commit(const std::string& ref) {
    return ref.size() == 40 && std::all_of(ref.begin(), ref.end(), [](unsigned char ch) {
        return std::isxdigit(ch) != 0;
    });
}

std::string percent_encode(std::string_view text) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string encoded;
    for (const unsigned char ch : text) {
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == '~') {
            encoded.push_back(static_cast<char>(ch));
        } else {
            encoded.push_back('%');
            encoded.push_back(kHex[ch >> 4]);
            encoded.push_back(kHex[ch & 0x0f]);
        }
    }
    return encoded;
}

/// \brief files a repo carries for people rather than for loading the model
bool is_documentation(const std::string& path) {
    const std::string name = lower(path);
    return name == ".gitattributes" || (name.size() > 3 && name.compare(name.size() - 3, 3, ".md") == 0);
}

/// \brief whether Windows reads a file or folder name as another one, or as a device
/// \note It drops a trailing '.' or ' ' ("config.json." is config.json), and NUL, CON, PRN,
///       AUX, COM1-9 and LPT1-9 are devices whatever extension follows ("nul.txt").
bool is_windows_alias(const std::string& name) {
    if (name.empty() || name.back() == '.' || name.back() == ' ') return true;
    std::string stem = lower(name.substr(0, name.find('.')));
    while (!stem.empty() && stem.back() == ' ') stem.pop_back();
    if (stem == "con" || stem == "prn" || stem == "aux" || stem == "nul") return true;
    return stem.size() == 4 && (stem.compare(0, 3, "com") == 0 || stem.compare(0, 3, "lpt") == 0) &&
           stem[3] >= '1' && stem[3] <= '9';
}

/// \brief whether a repo path names a file inside the model folder that is not one of flm's own
/// \note The same answer on every system: a model folder can be on a file system that
///       ignores case, where ".FLM-UPDATE" is the staging folder. ".flm-" names are flm's.
bool is_model_path(const std::string& path) {
    if (path.empty() || path.find_first_of("\\:") != std::string::npos) return false;
    const std::filesystem::path relative(path);
    if (relative.has_root_path() || relative.has_root_name()) return false;
    for (const auto& part : relative) {
        if (part == ".." || part == "." || is_windows_alias(part.string())) return false;
    }
    return lower(relative.begin()->string()).rfind(kOwnPrefix, 0) != 0;
}

std::vector<std::string> entry_files(const nlohmann::json& entry) {
    std::vector<std::string> files;
    const auto listed = entry.find("files");
    if (listed == entry.end() || !listed->is_array()) return files;
    for (const auto& file : *listed) {
        if (file.is_string()) files.push_back(file.get<std::string>());
    }
    return files;
}

std::string string_at(const nlohmann::json& object, const char* key) {
    const auto value = object.find(key);
    return value != object.end() && value->is_string() ? value->get<std::string>() : std::string();
}

/// \brief the entry's file_sources: the files it takes from other repos at fixed commits
nlohmann::json file_sources_of(const nlohmann::json& object) {
    const auto sources = object.find("file_sources");
    return sources != object.end() && sources->is_object() ? *sources : nlohmann::json::object();
}

/// \param http the HTTP status of the answer, 0 when none came
std::optional<Revision> fetch_revision(const Fetch& fetch, const std::string& repo, const std::string& ref,
                                       bool use_hf_token, std::string& error, long* http = nullptr) {
    const auto response = fetch(revision_api_url(repo, ref), use_hf_token);
    if (http) *http = response.status;
    if (response.status != 200) {
        if (response.status == 0) {
            error = response.error.empty() ? "no answer from Hugging Face" : response.error;
            return std::nullopt;
        }
        error = "HTTP " + std::to_string(response.status);
        const auto body = nlohmann::json::parse(response.body, nullptr, /*allow_exceptions=*/false);
        if (body.is_object()) {
            if (const auto text = string_at(body, "error"); !text.empty()) error += ": " + text;
        }
        if (response.status == 401 || response.status == 403 || response.status == 404) {
            error += use_hf_token ? " (HF_TOKEN must be a token that can read " + repo + ")"
                                  : " (a private repo needs \"use_hf_token\": true in its catalog entry)";
        }
        return std::nullopt;
    }
    try {
        return parse_revision(response.body);
    } catch (const std::exception& e) {
        error = e.what();
        return std::nullopt;
    }
}

std::string short_commit(const std::string& sha) { return sha.substr(0, 8); }

std::string format_size(std::uint64_t bytes) {
    char text[32];
    const double value = static_cast<double>(bytes);
    if (bytes >= (1ull << 30)) std::snprintf(text, sizeof text, "%.2f GB", value / (1ull << 30));
    else if (bytes >= (1ull << 20)) std::snprintf(text, sizeof text, "%.1f MB", value / (1ull << 20));
    else std::snprintf(text, sizeof text, "%.1f KB", value / 1024);
    return text;
}

/// \brief the paths themselves when there are few, else how many
std::string name_files(const std::vector<std::string>& files) {
    if (files.size() > 4) return std::to_string(files.size()) + " files";
    std::string joined;
    for (const auto& file : files) joined += (joined.empty() ? "" : ", ") + file;
    return joined;
}

/// \brief "changes a, adds b, removes c (1.2 GB)"
std::string difference(const Check& check) {
    std::string what;
    for (const auto& [verb, files] : {std::pair{"changes ", &check.changed}, std::pair{"adds ", &check.added},
                                      std::pair{"removes ", &check.removed}}) {
        if (files->empty()) continue;
        what += (what.empty() ? "" : ", ") + std::string(verb) + name_files(*files);
    }
    if (check.download_bytes) what += " (" + format_size(check.download_bytes) + ")";
    return what;
}

/// \brief "amd/Repo 478cbec3 (2026-12-16)"
std::string remote_name(const Check& check) {
    std::string name = check.source.repo + " " + short_commit(check.remote.sha);
    if (check.remote.last_modified.size() >= 10) name += " (" + check.remote.last_modified.substr(0, 10) + ")";
    return name;
}

bool file_is(const std::filesystem::path& path, const FileInfo& file, const Tools& tools) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) || error) return false;
    if (std::filesystem::file_size(path, error) != file.size || error) return false;
    return file.sha256.empty() ? lower(tools.blob_oid(path)) == file.oid : lower(tools.sha256(path)) == file.sha256;
}

bool is_there(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::exists(path, error);
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

/// \brief write a file whole or not at all: a reader never sees half of it
bool write_text(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::path part = path;
    part += ".part";
    {
        std::ofstream stream(part, std::ios::binary | std::ios::trunc);
        stream << text;
        stream.flush();
        if (!stream.good()) return false;
    }
    std::error_code error;
    std::filesystem::rename(part, path, error);
    return !error;
}

/// \brief rename a file, making the folders above its new place
std::error_code move_file(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::error_code error;
    std::filesystem::create_directories(to.parent_path(), error);
    if (!error) std::filesystem::rename(from, to, error);
    return error;
}

std::vector<std::filesystem::path> files_under(const std::filesystem::path& folder) {
    std::vector<std::filesystem::path> files;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator entry(folder, error), end; !error && entry != end;
         entry.increment(error)) {
        if (entry->is_regular_file(error) && !error) files.push_back(entry->path());
    }
    return files;
}

std::uint64_t folder_size(const std::filesystem::path& folder) {
    std::uint64_t bytes = 0;
    for (const auto& file : files_under(folder)) {
        std::error_code error;
        const auto size = std::filesystem::file_size(file, error);
        if (!error) bytes += size;
    }
    return bytes;
}

/// \brief take a swap back: its new files return to where they were staged, and the
///        installed files it moved out of the way return to the model folder
/// \return the files that could not be moved back
std::vector<std::string> undo_swap(const std::filesystem::path& model_dir, const std::filesystem::path& stage) {
    std::vector<std::string> stuck;
    // A new file is in place when it is no longer staged; one whose turn never came still is.
    std::istringstream journal(read_text(stage / kSwapJournal));
    for (std::string path; std::getline(journal, path);) {
        if (!is_model_path(path)) continue;
        const std::filesystem::path staged = stage / kStagedFiles / path;
        if (is_there(staged) || !is_there(model_dir / path)) continue;
        if (move_file(model_dir / path, staged)) stuck.push_back(path);
    }
    const std::filesystem::path old = stage / kOldFiles;
    for (const auto& file : files_under(old)) {
        const std::filesystem::path relative = file.lexically_relative(old);
        if (move_file(file, model_dir / relative)) stuck.push_back(relative.generic_string());
    }
    if (stuck.empty()) {
        std::error_code ignored;
        std::filesystem::remove(stage / kSwapJournal, ignored);
        std::filesystem::remove_all(old, ignored);
    }
    return stuck;
}

}  // namespace

std::optional<HfSource> hf_source(const nlohmann::json& entry) {
    const auto url_field = entry.find("url");
    if (url_field == entry.end() || !url_field->is_string()) return std::nullopt;
    std::string_view rest = url_field->get_ref<const std::string&>();
    if (rest.substr(0, kHub.size()) != kHub) return std::nullopt;
    rest.remove_prefix(kHub.size());
    rest = rest.substr(0, rest.find('?'));

    std::vector<std::string> parts;
    while (!rest.empty()) {
        const auto slash = rest.find('/');
        if (const auto part = rest.substr(0, slash); !part.empty()) parts.emplace_back(part);
        if (slash == std::string_view::npos) break;
        rest.remove_prefix(slash + 1);
    }
    HfSource source;
    if (parts.size() == 2) {
        source.ref = kTrackedBranch;
    } else if (parts.size() == 4 && parts[2] == "resolve") {
        source.ref = parts[3];
    } else {
        return std::nullopt;
    }
    source.repo = parts[0] + "/" + parts[1];
    source.pinned = is_commit(source.ref);
    if (source.pinned) source.ref = lower(source.ref);
    return source;
}

bool tracks_updates(const nlohmann::json& entry) {
    if (!entry.is_object() || string_at(entry, flm::backend::kBackendKey) != flm::backend::kOgaHipepBackendId) {
        return false;
    }
    const auto local = entry.find("local");
    if (local != entry.end() && local->is_boolean() && local->get<bool>()) return false;
    if (entry.contains("base_model") || entry.contains("preferred_source")) return false;
    return hf_source(entry).has_value();
}

std::string revision_api_url(const std::string& repo, const std::string& ref) {
    return std::string(kHub) + "api/models/" + repo + "/revision/" + percent_encode(ref) + "?blobs=true";
}

std::string file_url(const std::string& repo, const std::string& revision, const std::string& path) {
    std::string url = std::string(kHub) + repo + "/resolve/" + percent_encode(revision);
    std::string_view rest = path;
    while (true) {
        const auto slash = rest.find('/');
        url += "/" + percent_encode(rest.substr(0, slash));
        if (slash == std::string_view::npos) break;
        rest.remove_prefix(slash + 1);
    }
    return url + "?download=true";
}

bool same_contents(const FileInfo& a, const FileInfo& b) {
    if (!a.oid.empty() && !b.oid.empty()) return a.oid == b.oid;
    return !a.sha256.empty() && a.sha256 == b.sha256 && a.size == b.size;
}

Listing listing_of(const nlohmann::json& records) {
    Listing listing;
    if (!records.is_array()) return listing;
    for (const auto& record : records) {
        if (!record.is_object()) continue;
        const std::string path = string_at(record, "path");
        const auto type = record.find("type");
        if (!is_model_path(path) || (type != record.end() && *type != "file")) continue;
        FileInfo file;
        if (const auto size = record.find("size"); size != record.end() && size->is_number_unsigned()) {
            file.size = size->get<std::uint64_t>();
        }
        file.oid = lower(string_at(record, "oid"));
        file.sha256 = lower(string_at(record, "sha256"));
        if (const auto lfs = record.find("lfs"); file.sha256.empty() && lfs != record.end() && lfs->is_object()) {
            file.sha256 = lower(string_at(*lfs, "oid"));
        }
        listing.emplace(path, std::move(file));
    }
    return listing;
}

nlohmann::json records_of(const Listing& listing) {
    nlohmann::json records = nlohmann::json::array();
    for (const auto& [path, file] : listing) {
        nlohmann::json record = {{"path", path}, {"size", file.size}};
        if (!file.oid.empty()) record["oid"] = file.oid;
        if (!file.sha256.empty()) record["lfs"] = {{"oid", file.sha256}, {"size", file.size}};
        records.push_back(std::move(record));
    }
    return records;
}

Revision parse_revision(const std::string& body) {
    const auto json = nlohmann::json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (json.is_discarded()) throw std::runtime_error("Hugging Face did not answer with JSON");
    if (!json.is_object() || !is_commit(string_at(json, "sha")) || !json.contains("siblings") ||
        !json.at("siblings").is_array()) {
        throw std::runtime_error("Hugging Face answered without a revision and its files");
    }
    Revision revision;
    revision.sha = lower(string_at(json, "sha"));
    revision.last_modified = string_at(json, "lastModified");
    for (const auto& sibling : json.at("siblings")) {
        if (!sibling.is_object()) continue;
        const std::string path = string_at(sibling, "rfilename");
        if (!is_model_path(path)) continue;
        FileInfo file;
        file.oid = lower(string_at(sibling, "blobId"));
        if (const auto size = sibling.find("size"); size != sibling.end() && size->is_number_unsigned()) {
            file.size = size->get<std::uint64_t>();
        }
        if (const auto lfs = sibling.find("lfs"); lfs != sibling.end() && lfs->is_object()) {
            file.sha256 = lower(string_at(*lfs, "sha256"));
        }
        // Without a hash a download cannot be verified, so such a file cannot be installed.
        if (file.oid.empty() && file.sha256.empty()) {
            throw std::runtime_error("Hugging Face listed " + path + " without a hash");
        }
        revision.files.emplace(path, std::move(file));
    }
    return revision;
}

std::optional<Record> read_record(const std::filesystem::path& model_dir) {
    std::ifstream stream(model_dir / kRecordFile, std::ios::binary);
    if (!stream.is_open()) return std::nullopt;
    const auto json = nlohmann::json::parse(stream, nullptr, /*allow_exceptions=*/false);
    if (!json.is_object() || string_at(json, "schema") != kRecordSchema) return std::nullopt;
    Record record;
    record.repo = string_at(json, "repo");
    record.revision = lower(string_at(json, "revision"));
    record.catalog_revision = string_at(json, "catalog_revision");
    record.files = entry_files(json);
    record.listing = listing_of(json.value("records", nlohmann::json::array()));
    record.file_sources = file_sources_of(json);
    const auto complete = json.find("complete");
    record.complete = complete != json.end() && complete->is_boolean() && complete->get<bool>();
    if (record.repo.empty() || !is_commit(record.revision) || record.files.empty()) return std::nullopt;
    for (const auto& file : record.files) {
        // A file the record gives no hash for cannot be verified, so the record says nothing.
        const auto listed = record.listing.find(file);
        if (listed == record.listing.end() || (listed->second.oid.empty() && listed->second.sha256.empty())) {
            return std::nullopt;
        }
    }
    return record;
}

void write_record(const std::filesystem::path& model_dir, const Record& record) {
    const nlohmann::json json = {
        {"schema", kRecordSchema},
        {"repo", record.repo},
        {"revision", record.revision},
        {"catalog_revision", record.catalog_revision},
        {"files", record.files},
        {"file_sources", record.file_sources.is_object() ? record.file_sources : nlohmann::json::object()},
        {"complete", record.complete},
        {"records", records_of(record.listing)},
    };
    const std::filesystem::path path = model_dir / kRecordFile;
    if (!write_text(path, json.dump(2) + "\n")) throw std::runtime_error("could not write " + path.string());
}

bool overrides_catalog(const Record& record, const nlohmann::json& entry) {
    const auto source = hf_source(entry);
    if (!source || record.repo != source->repo || record.catalog_revision != source->ref) return false;
    // The files other repos supply were verified against the commits the catalog named then.
    if (record.file_sources != file_sources_of(entry)) return false;
    const auto required = entry_files(entry);
    return std::all_of(required.begin(), required.end(), [&](const std::string& file) {
        return std::find(record.files.begin(), record.files.end(), file) != record.files.end();
    });
}

nlohmann::json with_record(nlohmann::json entry, const Record& record) {
    entry["url"] = std::string(kHub) + record.repo + "/resolve/" + record.revision;
    entry["files"] = record.files;
    entry["file_records"] = records_of(record.listing);
    return entry;
}

std::optional<Version> parse_version(std::string_view text) {
    Version version;
    for (auto* component : {&version.major, &version.minor, &version.patch}) {
        const auto dot = text.find('.');
        const auto part = text.substr(0, dot);
        const bool last = component == &version.patch;
        if (part.empty() || last != (dot == std::string_view::npos)) return std::nullopt;
        const auto [end, error] = std::from_chars(part.data(), part.data() + part.size(), *component);
        if (error != std::errc{} || end != part.data() + part.size()) return std::nullopt;
        if (!last) text.remove_prefix(dot + 1);
    }
    return version;
}

std::string version_text(Version version) {
    return std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
           std::to_string(version.patch);
}

std::optional<Version> hipep_minimum(const std::string& body) {
    // The same reading as the oga-hipep backend's at load (ReadHipEpMinimum).
    const auto json = nlohmann::json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (!json.is_object()) throw std::runtime_error("it is not a JSON object");
    const auto schema = json.find("schema_version");
    if (schema == json.end() || !schema->is_number_integer() || *schema != 1) {
        throw std::runtime_error("expected schema_version 1");
    }
    const auto runtimes = json.find("runtimes");
    if (runtimes == json.end() || !runtimes->is_object()) throw std::runtime_error("expected a runtimes object");
    const auto hipep = runtimes->find("hip-ep");
    if (hipep == runtimes->end()) return std::nullopt;
    const auto version = hipep->is_object() ? parse_version(string_at(*hipep, "min_version")) : std::nullopt;
    if (!version) throw std::runtime_error("hip-ep min_version must be a major.minor.patch string");
    return version;
}

Check check(const std::string& tag, const nlohmann::json& entry, const nlohmann::json& catalog_records,
            const std::filesystem::path& model_dir, std::optional<Version> hipep, const Fetch& fetch) {
    Check out;
    out.tag = tag;
    out.hipep = hipep;
    const auto source = hf_source(entry);
    if (!source) {
        out.note = "its files do not come from a Hugging Face repo";
        return out;
    }
    out.source = *source;
    const auto token = entry.find("use_hf_token");
    out.use_hf_token = token != entry.end() && token->is_boolean() && token->get<bool>();

    // What is installed: the record's revision, or else the one the catalog names. A record
    // of a revision, or of file_sources, the catalog no longer names describes files the
    // next pull replaces: its hashes must not end up beside the sources the entry names now.
    Listing installed;
    bool whole = false;  // `installed` lists every file of the installed revision
    const std::vector<std::string> required = entry_files(entry);
    if (const auto record = read_record(model_dir); record && overrides_catalog(*record, entry)) {
        out.recorded = true;
        out.installed_revision = record->revision;
        out.installed_files = record->files;
        installed = record->listing;
        whole = record->complete;
    } else {
        if (source->pinned) out.installed_revision = source->ref;
        out.installed_files = required;
        installed = listing_of(catalog_records);
    }
    // The files another repo supplies at a fixed commit are not this repo's to change.
    out.file_sources = file_sources_of(entry);
    for (const auto& path : out.installed_files) {
        if (!out.file_sources.contains(path)) continue;
        const auto known = installed.find(path);
        if (known == installed.end()) {
            out.note = "nothing says which " + path + " is installed";
            return out;
        }
        out.foreign.emplace(path, known->second);
    }

    std::string error;
    auto head = fetch_revision(fetch, source->repo, source->pinned ? kTrackedBranch : source->ref,
                               out.use_hf_token, error);
    if (!head) {
        out.note = error;
        return out;
    }
    out.remote = std::move(*head);
    out.status = Status::UpToDate;
    if (out.remote.sha == out.installed_revision) return out;

    // Which files are new depends on what the installed revision had, and neither
    // model_info.json nor a record a pull wrote lists more of it than the installed files:
    // the Hub is asked. When it no longer has that revision, or the entry follows a branch
    // and nothing is recorded, `before` stays unknown.
    std::optional<Listing> before;
    if (whole) {
        before = installed;
    } else if (is_commit(out.installed_revision)) {
        long http = 0;
        if (auto revision = fetch_revision(fetch, source->repo, out.installed_revision, out.use_hf_token, error, &http)) {
            before = std::move(revision->files);
        } else if (http != 404) {
            out.status = Status::Unknown;
            out.note = "could not read the installed revision " + short_commit(out.installed_revision) + " of " +
                       source->repo + ": " + error;
            return out;
        }
    }

    std::vector<std::string> left_out;  // not installed, and not known to be new
    const std::set<std::string> on_disk(out.installed_files.begin(), out.installed_files.end());
    for (const auto& [path, file] : out.remote.files) {
        if (is_documentation(path) || out.file_sources.contains(path)) continue;
        if (on_disk.count(path)) {
            const auto known = installed.find(path);
            if (known != installed.end() && same_contents(known->second, file)) continue;
            out.changed.push_back(path);
        } else {
            // A file the installed revision has too and that was left out when it was
            // installed is one FastFlowLM does not load: it stays out, changed or not.
            // With that revision unknown, only the file FastFlowLM reads beside the
            // catalog's can be told to be new; an update says which others it leaves out.
            if (before) {
                if (before->count(path)) continue;
            } else if (path != kRuntimeCompatibilityFile) {
                left_out.push_back(path);
                continue;
            }
            out.added.push_back(path);
        }
        out.download_bytes += file.size;
    }
    std::vector<std::string> lost;
    for (const auto& path : out.installed_files) {
        if (out.remote.files.count(path) || out.foreign.count(path)) continue;
        const bool needed = std::find(required.begin(), required.end(), path) != required.end();
        (needed ? lost : out.removed).push_back(path);
    }
    if (out.changed.empty() && out.added.empty() && out.removed.empty() && lost.empty()) return out;

    const std::string newer = "newer files on Hugging Face (" + remote_name(out) + ") ";
    if (!lost.empty()) {
        out.note = newer + "have no " + name_files(lost) + ", which this FastFlowLM loads";
        return out;
    }
    if (out.remote.files.count(kRuntimeCompatibilityFile)) {
        const auto response =
            fetch(file_url(source->repo, out.remote.sha, kRuntimeCompatibilityFile), out.use_hf_token);
        if (response.status != 200) {
            out.status = Status::Unknown;
            out.note = std::string("could not read ") + kRuntimeCompatibilityFile + " of " + remote_name(out) + ": " +
                       (response.status ? "HTTP " + std::to_string(response.status)
                                        : response.error.empty() ? "no answer from Hugging Face" : response.error);
            return out;
        }
        try {
            out.required_hipep = hipep_minimum(response.body);
        } catch (const std::exception& e) {
            out.note = newer + "cannot be loaded: " + kRuntimeCompatibilityFile + ": " + e.what();
            return out;
        }
        if (out.required_hipep && (!hipep || *hipep < *out.required_hipep)) {
            out.note = newer + "need hip-ep " + version_text(*out.required_hipep) + " or later; this FastFlowLM " +
                       (hipep ? "runs hip-ep " + version_text(*hipep) : "has no hip-ep runtime");
            return out;
        }
    }
    out.status = Status::UpdateAvailable;
    if (!left_out.empty()) {
        out.note = name_files(left_out) + " not fetched: whether they are new cannot be told, because " +
                   (is_commit(out.installed_revision)
                        ? "Hugging Face no longer has the installed revision " + short_commit(out.installed_revision)
                        : std::string("the installed revision is not known"));
    }
    return out;
}

const char* status_name(Status status) {
    switch (status) {
        case Status::UpToDate: return "up_to_date";
        case Status::UpdateAvailable: return "update_available";
        case Status::Unknown: return "unknown";
    }
    return "unknown";
}

nlohmann::json to_json(const Check& check) {
    const auto or_null = [](const std::string& text) {
        return text.empty() ? nlohmann::json(nullptr) : nlohmann::json(text);
    };
    const auto version = [](const std::optional<Version>& value) {
        return value ? nlohmann::json(version_text(*value)) : nlohmann::json(nullptr);
    };
    nlohmann::json out = {
        {"status", status_name(check.status)},
        {"note", or_null(check.note)},
        {"repo", or_null(check.source.repo)},
        {"installed_revision", or_null(check.installed_revision)},
        {"recorded", check.recorded},
        {"remote_revision", or_null(check.remote.sha)},
        {"last_modified", or_null(check.remote.last_modified)},
        {"changed", check.changed},
        {"added", check.added},
        {"removed", check.removed},
        {"download_bytes", check.download_bytes},
        {"required_hipep", version(check.required_hipep)},
        {"hipep", version(check.hipep)},
    };
    if (check.status == Status::UpdateAvailable) out["command"] = "flm pull " + check.tag + " --update";
    return out;
}

std::string describe(const Check& check, bool with_command) {
    switch (check.status) {
        case Status::UpToDate:
            if (!check.note.empty()) return "up to date: " + check.note;
            return "up to date (" + check.source.repo + " " +
                   short_commit(check.installed_revision.empty() ? check.remote.sha : check.installed_revision) + ")";
        case Status::UpdateAvailable: {
            std::string text = "update available: " + remote_name(check) + " " + difference(check);
            if (check.required_hipep) text += ", for hip-ep " + version_text(*check.required_hipep) + " or later";
            if (!check.note.empty()) text += "; " + check.note;
            return with_command ? text + "; run `flm pull " + check.tag + " --update`" : text;
        }
        case Status::Unknown:
            return "not checked: " + check.note;
    }
    return {};
}

std::string recover(const std::filesystem::path& model_dir) {
    const std::filesystem::path stage = model_dir / kStagingFolder;
    if (!is_there(stage / kSwapJournal)) return {};
    // The record is the last thing a swap writes: once it names the staged revision the
    // swap was whole, and only what it left behind is in the way. A record that was there
    // before the swap can name that revision too, so every new file must be in place as
    // well: with one still staged, old/ has installed files that go back, not away.
    bool in_place = true;
    std::istringstream journal(read_text(stage / kSwapJournal));
    for (std::string path; in_place && std::getline(journal, path);) {
        if (!is_model_path(path)) continue;
        in_place = !is_there(stage / kStagedFiles / path) && is_there(model_dir / path);
    }
    if (const auto record = read_record(model_dir);
        in_place && record && record->revision == read_text(stage / kStageRevision)) {
        std::error_code ignored;
        std::filesystem::remove(stage / kSwapJournal, ignored);
        std::filesystem::remove_all(stage, ignored);
        return {};
    }
    const auto stuck = undo_swap(model_dir, stage);
    if (stuck.empty()) return {};
    return "an update of this model was interrupted while it replaced the files, and " + name_files(stuck) +
           " could not be put back from " + stage.string() + ": the model is a mix of two revisions. Stop any flm "
           "that uses it and run the command again. Do not delete that folder: it holds the installed files that "
           "are not back yet";
}

Applied apply(const Check& check, const std::filesystem::path& model_dir, bool force, const Tools& tools) {
    Applied applied;
    if (check.status != Status::UpdateAvailable) {
        applied.error = "there is no update to apply";
        return applied;
    }
    const Listing& head = check.remote.files;
    const auto log = [&](const std::string& text) {
        if (tools.log) tools.log(text);
    };
    const std::filesystem::path stage = model_dir / kStagingFolder;
    const std::filesystem::path staged_files = stage / kStagedFiles;
    const auto kept = [&] {
        return "The downloaded files are kept in " + stage.string() + " (" + format_size(folder_size(stage)) +
               "): the same command goes on from them, and deleting that folder gives the update up.";
    };

    if (applied.error = recover(model_dir); !applied.error.empty()) return applied;

    // Without a record nothing says that the files another repo supplies are the ones the
    // entry names, and the record written below would say so.
    if (!check.recorded) {
        for (const auto& [path, file] : check.foreign) {
            if (file_is(model_dir / path, file, tools)) continue;
            applied.error = path + " is not the file this FastFlowLM installs for " + check.tag + "; run `flm pull " +
                            check.tag + "` first, then the update again";
            return applied;
        }
    }

    // The files the model has afterwards, and the ones of them to fetch.
    std::set<std::string> target;
    for (const auto& path : check.installed_files) {
        if (head.count(path) && !check.foreign.count(path)) target.insert(path);
    }
    target.insert(check.changed.begin(), check.changed.end());
    target.insert(check.added.begin(), check.added.end());
    std::set<std::string> wanted = target;
    if (!force) {
        std::set<std::string> differs(check.changed.begin(), check.changed.end());
        differs.insert(check.added.begin(), check.added.end());
        // Without a record nothing says what was installed, so the files that stay are hashed once.
        if (!check.recorded) {
            log("Verifying the installed files against " + check.source.repo + " " + short_commit(check.remote.sha) + "...");
        }
        // A file that is the newer one already is not fetched.
        std::erase_if(wanted, [&](const std::string& path) {
            if (check.recorded && !differs.count(path)) return true;
            return file_is(model_dir / path, head.at(path), tools);
        });
    }

    // Staged files of another revision are of no use, and must not be taken for this one's.
    std::error_code error;
    if (is_there(stage) && read_text(stage / kStageRevision) != check.remote.sha) {
        std::filesystem::remove_all(stage, error);
        if (error || is_there(stage)) {
            applied.error = "could not remove the files of an earlier update in " + stage.string() +
                            (error ? ": " + error.message() : std::string()) +
                            "; delete that folder and run the command again";
            return applied;
        }
    }
    std::filesystem::create_directories(staged_files, error);
    if (error || !write_text(stage / kStageRevision, check.remote.sha)) {
        applied.error = "could not create " + stage.string();
        return applied;
    }

    nlohmann::json downloads = nlohmann::json::array();
    std::uint64_t bytes = 0;
    for (const auto& path : wanted) {
        const FileInfo& file = head.at(path);
        // A file an earlier run staged is used if it is still the file it verified.
        if (file_is(staged_files / path, file, tools)) continue;
        const bool lfs = !file.sha256.empty();
        downloads.push_back({
            {"file", path},
            {"size", static_cast<float>(file.size) / 1024 / 1024},
            {"expected_size", file.size},
            {"url", file_url(check.source.repo, check.remote.sha, path)},
            {"localpath", (staged_files / path).string()},
            {"oid", lfs ? file.sha256 : file.oid},
            {"is_lfs", lfs},
            {"hash_algorithm", lfs ? "sha256" : "git_blob_sha1"},
            {"use_hf_token", check.use_hf_token},
        });
        bytes += file.size;
    }
    if (tools.free_space && bytes) {
        const std::uintmax_t available = tools.free_space(model_dir);
        if (bytes + kSpaceMargin > available) {
            applied.error = "the update needs " + format_size(bytes + kSpaceMargin) + " free in " + model_dir.string() +
                            " beside the installed files, and " + format_size(available) + " is free";
            return applied;
        }
    }
    log("Updating to " + remote_name(check) + ": " + std::to_string(wanted.size()) + " file(s), " +
        format_size(bytes) + " to download");
    if (!downloads.empty() && (!tools.download || !tools.download(downloads))) {
        applied.error = "the download failed, so the installed files are as they were; run the command again to "
                        "resume. " + kept();
        return applied;
    }

    // The swap. An installed file moves to old/ before the new one takes its place, and
    // the journal names the new ones, so a swap that stops half way is taken back: below
    // when a file cannot be moved, by recover() when the process was killed.
    // Largest first: the weights are the files a running flm holds open, so a model in
    // use is refused at the first file.
    std::vector<std::string> order(wanted.begin(), wanted.end());
    std::stable_sort(order.begin(), order.end(), [&](const std::string& a, const std::string& b) {
        return head.at(a).size > head.at(b).size;
    });
    std::string journal;
    for (const auto& path : order) journal += path + "\n";
    if (!write_text(stage / kSwapJournal, journal)) {
        applied.error = "could not write " + (stage / kSwapJournal).string() + ". " + kept();
        return applied;
    }
    std::string failure;
    const auto move_out = [&](const std::string& path) {
        const std::filesystem::path installed = model_dir / path;
        if (!is_there(installed)) return true;
        const std::error_code failed = move_file(installed, stage / kOldFiles / path);
        if (failed) failure = "could not replace " + installed.string() + ": " + failed.message();
        return !failed;
    };
    for (const auto& path : order) {
        if (!move_out(path)) break;
        if (const std::error_code failed = move_file(staged_files / path, model_dir / path)) {
            failure = "could not put " + (model_dir / path).string() + " in place: " + failed.message();
            break;
        }
        applied.fetched.push_back(path);
    }
    for (const auto& path : check.removed) {
        if (!failure.empty() || !move_out(path)) break;
    }
    if (failure.empty()) {
        // The record: this revision's files, and the ones another repo supplies as they were.
        std::set<std::string> files = target;
        Listing listing = head;
        for (const auto& [path, file] : check.foreign) {
            files.insert(path);
            listing[path] = file;
        }
        try {
            write_record(model_dir, {check.source.repo, check.remote.sha, check.source.ref,
                                     std::vector<std::string>(files.begin(), files.end()), std::move(listing),
                                     check.file_sources, /*complete=*/true});
        } catch (const std::exception& e) {
            failure = e.what();
        }
    }
    if (!failure.empty()) {
        while (failure.size() > 1 && failure.back() == '.') failure.pop_back();  // a system message ends in one
        const std::size_t replaced = applied.fetched.size();
        applied.fetched.clear();
        const auto stuck = undo_swap(model_dir, stage);
        if (stuck.empty()) {
            applied.error = failure + ". " +
                            (replaced ? "The " + std::to_string(replaced) + " file(s) already replaced were put back, so"
                                      : std::string("No file was replaced, so")) +
                            " the model is as it was. If a running flm uses the model, stop it; then run the command "
                            "again. " + kept();
        } else {
            // Not kept(): here the folder is not only the update's to give up.
            applied.error = failure + ", and " + name_files(stuck) + " could not be put back: the model is a mix of "
                            "two revisions until `flm pull " + check.tag + " --update` completes, so do not run it "
                            "before. Do not delete " + stage.string() + ": its `" + kOldFiles + "` folder holds the "
                            "installed files that are not back yet, beside the downloaded ones.";
        }
        return applied;
    }
    // The journal first: without it, what is left of the folder is not a swap to take back.
    std::filesystem::remove(stage / kSwapJournal, error);
    std::filesystem::remove_all(stage, error);
    applied.ok = true;
    return applied;
}

}  // namespace flm::model_update
