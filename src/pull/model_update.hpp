/*!
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file model_update.hpp
 * \brief Whether a Hugging Face repo has newer files than the installed ones of an
 *        oga-hipep model (`flm list --check-updates`), and moving to them
 *        (`flm pull <tag> --update`).
 * \note The catalog pins each oga-hipep entry to one commit of its repo, and that is
 *       what a plain `flm pull` installs. What is installed is written to a record in
 *       the model folder, so an update is compared with the files on disk and not with
 *       the catalog, which only a FastFlowLM release changes.
 * \note Nothing here reaches the network or hashes a file itself: both come in through
 *       the Fetch and the Tools it is given.
 */
#pragma once

#include "download_model.hpp"
#include "nlohmann/json.hpp"
#include <compare>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace flm::model_update {

/// \brief the record of the installed revision, in the model folder
inline constexpr const char* kRecordFile = ".flm-model-revision.json";
/// \brief where an update keeps the files it downloaded until all of them are there
inline constexpr const char* kStagingFolder = ".flm-update";
inline constexpr const char* kRuntimeCompatibilityFile = "runtime_compatibility.json";

/// \brief the Hugging Face repo and ref a catalog entry downloads its files from
struct HfSource {
    std::string repo;     ///< e.g. "amd/Qwen3.5-9B_gpuep_1.0_gpu_128"
    std::string ref;      ///< what the entry's url resolves: a commit, or a branch ("main" when it names none)
    bool pinned = false;  ///< ref is a 40-character commit id
};

/// \brief the entry's source, or nullopt when its url is not a Hugging Face repo
std::optional<HfSource> hf_source(const nlohmann::json& entry);

/// \brief whether the entry is an oga-hipep model that follows its Hugging Face repo
/// \note Not a --model-dir folder, which flm never downloads, and not an entry whose
///       files come from two packages (base_model) or one of two sources (preferred_source).
///       A file the entry takes from another repo at a fixed commit ("file_sources", the
///       upstream model's config.json for most of them) is not followed: it stays as the
///       catalog names it, and the entry's own repo is what is compared.
bool tracks_updates(const nlohmann::json& entry);

/// \brief the Hub API url describing repo at ref, with each file's blob id and size
std::string revision_api_url(const std::string& repo, const std::string& ref);

/// \brief the url of one file of repo at revision
std::string file_url(const std::string& repo, const std::string& revision, const std::string& path);

struct FileInfo {
    std::uint64_t size = 0;
    std::string oid;     ///< git blob id; for an LFS file, its pointer's
    std::string sha256;  ///< the LFS object's hash, empty for a file kept in git
};

/// \brief the files of one revision, by path in the repo
using Listing = std::map<std::string, FileInfo>;

bool same_contents(const FileInfo& a, const FileInfo& b);

/// \brief a listing from model_info.json-style records ({path, size, oid, lfs: {oid}})
Listing listing_of(const nlohmann::json& records);

/// \brief model_info.json-style records of a listing
nlohmann::json records_of(const Listing& listing);

/// \brief one revision of a repo, as the Hub's revision API describes it
struct Revision {
    std::string sha;
    std::string last_modified;
    Listing files;
};

/// \throws std::runtime_error when body is not a revision description
Revision parse_revision(const std::string& body);

/// \brief what `flm pull` installed in a model folder
struct Record {
    std::string repo;
    std::string revision;          ///< the commit the files are
    std::string catalog_revision;  ///< what the catalog entry named when they were installed
    std::vector<std::string> files;  ///< the files installed, the catalog's and any an update added
    Listing listing;               ///< the installed files at least, and the files other repos supply
    nlohmann::json file_sources = nlohmann::json::object();  ///< the entry's file_sources when they were installed
    /// \brief listing has every file of the revision: an update's record, which reads the
    ///        revision from the Hub. A pull's has what model_info.json lists, the installed files.
    bool complete = false;
};

/// \return nullopt when the folder has no record, or one that cannot be read
std::optional<Record> read_record(const std::filesystem::path& model_dir);

/// \throws std::runtime_error when the record cannot be written
void write_record(const std::filesystem::path& model_dir, const Record& record);

/// \brief whether the record, not the catalog, says which files the entry has
/// \note Only while the catalog still names the revision, and the file_sources, it named
///       when the record was written: a FastFlowLM release that pins another one is
///       followed by the next pull.
bool overrides_catalog(const Record& record, const nlohmann::json& entry);

/// \brief the entry with the record's revision as its source and its files and hashes
nlohmann::json with_record(nlohmann::json entry, const Record& record);

/// \brief a hip-ep version
struct Version {
    std::uint32_t major = 0;
    std::uint32_t minor = 0;
    std::uint32_t patch = 0;
    friend auto operator<=>(const Version&, const Version&) = default;
};

/// \return nullopt unless text is "major.minor.patch"
std::optional<Version> parse_version(std::string_view text);
std::string version_text(Version version);

/// \brief the hip-ep min_version a runtime_compatibility.json states
/// \return nullopt when it names no hip-ep runtime
/// \throws std::runtime_error when the file is not what the oga-hipep backend loads
std::optional<Version> hipep_minimum(const std::string& body);

using Fetch = std::function<download_utils::HttpResponse(const std::string& url, bool use_hf_token)>;

enum class Status {
    UpToDate,         ///< nothing newer that this FastFlowLM can run
    UpdateAvailable,  ///< newer files that this FastFlowLM can run: `flm pull <tag> --update`
    Unknown           ///< Hugging Face could not be asked
};

struct Check {
    std::string tag;
    Status status = Status::Unknown;
    /// \brief why Hugging Face was not asked, or why its newer files are not offered; with an
    ///        update, the files of the repo it leaves out because they cannot be told to be new
    std::string note;
    HfSource source;
    bool use_hf_token = false;
    /// \brief the installed revision comes from a record, not from the catalog
    /// \note Only a record the catalog has not overtaken (overrides_catalog): one written
    ///       for another pin, or for other file_sources, is passed over.
    bool recorded = false;
    std::string installed_revision;  ///< empty when the catalog follows a branch and nothing is recorded
    std::vector<std::string> installed_files;
    nlohmann::json file_sources = nlohmann::json::object();  ///< the entry's file_sources
    Listing foreign;                 ///< installed files another repo supplies (file_sources): an update leaves them
    Revision remote;                 ///< the newest revision of the branch
    std::vector<std::string> changed;  ///< installed files the branch has with other contents
    std::vector<std::string> added;    ///< files of the branch that the installed revision did not have
    std::vector<std::string> removed;  ///< installed files the branch no longer has
    std::uint64_t download_bytes = 0;  ///< size of the changed and added files
    std::optional<Version> required_hipep;  ///< min_version of the branch's runtime_compatibility.json
    std::optional<Version> hipep;           ///< the hip-ep this FastFlowLM runs
};

/// \brief compare an installed model with the newest revision of its repo
/// \param entry the catalog entry
/// \param catalog_records the entry's records in model_info.json
/// \param hipep the hip-ep version this FastFlowLM runs; nullopt in a build without one
/// \note Newer files are offered when the repo's files differ from the installed ones
///       and, if the newer revision has a runtime_compatibility.json, its hip-ep
///       min_version is not above `hipep`. Otherwise the model is up to date.
/// \note A file that is not installed is new only if the installed revision did not have
///       it. A record an update wrote lists that revision whole; otherwise the Hub is
///       asked for it, one more request, and only when the repo has moved. If the Hub no
///       longer has that revision, runtime_compatibility.json alone can be new, and
///       `note` names the other files an update then leaves out.
/// \note The newest revision is that of `main` when the catalog pins a commit, which is
///       taken to be a commit of main: nothing here tells an older branch from a newer one.
Check check(const std::string& tag, const nlohmann::json& entry, const nlohmann::json& catalog_records,
            const std::filesystem::path& model_dir, std::optional<Version> hipep, const Fetch& fetch);

const char* status_name(Status status);

/// \brief the "update" object `flm list --check-updates --json` adds to a model
nlohmann::json to_json(const Check& check);

/// \brief what `flm list --check-updates` prints after the model's tag
/// \param with_command name the command that installs an available update
std::string describe(const Check& check, bool with_command = true);

/// \brief what apply() does through its caller
struct Tools {
    /// \brief fetch each {url, localpath, expected_size, oid, ...}, verified; false when one failed
    std::function<bool(const nlohmann::json& downloads)> download;
    std::function<std::string(const std::filesystem::path&)> sha256;
    std::function<std::string(const std::filesystem::path&)> blob_oid;
    std::function<void(const std::string&)> log;
    /// \brief bytes free where the model folder is; unset skips the check
    std::function<std::uintmax_t(const std::filesystem::path&)> free_space;
};

struct Applied {
    bool ok = false;
    std::string error;
    std::vector<std::string> fetched;  ///< the files that were replaced or added; none when !ok
};

/// \brief take back a swap that apply() did not finish because the process was killed
/// \return empty, or why the model could not be put back as its record says
/// \note Nothing to do unless kStagingFolder has a swap journal. apply() calls it first;
///       call it before check() too, which reads what is on disk.
std::string recover(const std::filesystem::path& model_dir);

/// \brief move an installed model to check.remote
/// \param force download every file of the revision, not only the changed and added ones
/// \note The files are downloaded to kStagingFolder and verified there; until all of
///       them are present the installed model is untouched, and a second call resumes.
///       Then they take the place of the installed ones, largest first, each installed
///       file moving to kStagingFolder until the record is written. When a file cannot
///       be moved, or the record not written, the ones already swapped are put back:
///       the model is one revision or the other, not a mix.
Applied apply(const Check& check, const std::filesystem::path& model_dir, bool force, const Tools& tools);

}  // namespace flm::model_update
