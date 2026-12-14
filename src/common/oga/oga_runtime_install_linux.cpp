// Copyright (c) 2026 Advanced Micro Devices, Inc.

// Linux counterpart of oga_runtime_install.cpp. Windows installs hip-ep under %LOCALAPPDATA%;
// this file installs the hip-ep Linux zip under $XDG_DATA_HOME/hip-ep (default
// ~/.local/share/hip-ep) and extracts it with unzip, bsdtar or python3. A package the user
// names with HIPEP_PKG_ROOT is used as is, and then nothing is downloaded.
#ifndef _WIN32

#include "oga_runtime_install.hpp"

#include "utils/debug_utils.hpp"

#include <fcntl.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

extern char** environ;

namespace flm::oga {
namespace {

constexpr std::string_view kManagedFolder = "hip-ep";
constexpr std::string_view kInstallerFolder = "hip-ep-install";
constexpr std::string_view kManagedPrefix = "flm-";
constexpr std::string_view kMarkerName = ".flm-hipep-install.json";
constexpr std::string_view kMarkerSchema = "flm-hipep-install/v1";
constexpr std::string_view kMarkerOwner = "FastFlowLM";
constexpr std::uint64_t kInstallSafetyMargin = 64ULL * 1024ULL * 1024ULL;

/// \note Linux packages carry no file version, so no minimum EP version is set. The Windows
///       installer pins the same hip-ep release; the version below names the install folder
///       (flm-0.5.5), so an installed flm-0.5.4 stays in use as it is.
const HipEpRuntimeRelease& BuiltInRelease() {
    static const HipEpRuntimeRelease release{
        "0.5.5",
        "hipep_0.5.5_linux.zip",
        "https://github.com/ROCm/hip-ep/releases/download/v0.5.5/hipep_0.5.5_linux.zip",
        552517890ULL,
        1529625975ULL,
        "d72f91190b0dc624205a7a2e1e1fb2889a428faf4de365b1911605e4852ca80e",
        std::nullopt,
    };
    return release;
}

std::string Text(const std::filesystem::path& path) { return path.string(); }

std::string BytesText(std::uint64_t bytes) {
    std::ostringstream stream;
    stream << (bytes >> 20) << " MiB";
    return stream.str();
}

struct Hooks {
    HipEpRuntimeRelease release;
    std::function<bool(const download_utils::DownloadRequest&, std::function<void(double)>)> download;
    std::function<void(const std::filesystem::path&, const std::filesystem::path&)> extract_archive;
    std::function<std::filesystem::space_info(const std::filesystem::path&)> space;
    std::function<void(std::string_view)> log;
    std::chrono::milliseconds lock_wait;
    std::chrono::milliseconds lock_poll;
};

Hooks ResolveHooks(const HipEpInstallHooks& hooks) {
    Hooks resolved;
    resolved.release = hooks.release.value_or(BuiltInRelease());
    resolved.download = hooks.download ? hooks.download : download_utils::download_file_atomic;
    resolved.extract_archive = hooks.extract_archive ? hooks.extract_archive : testing::ExtractHipEpArchiveWithTar;
    resolved.space = hooks.space ? hooks.space
                                 : [](const std::filesystem::path& path) {
                                       std::error_code error;
                                       const std::filesystem::space_info info = std::filesystem::space(path, error);
                                       if (error)
                                           throw std::runtime_error("failed to read free space for '" + Text(path) +
                                                                    "': " + error.message());
                                       return info;
                                   };
    resolved.log = hooks.log ? hooks.log : [](std::string_view text) { header_print("FLM", text); };
    resolved.lock_wait = hooks.lock_wait;
    resolved.lock_poll = hooks.lock_poll;
    return resolved;
}

void EnsureDirectories(const std::filesystem::path& path, std::string_view label) {
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error)
        throw std::runtime_error(std::string(label) + ": failed to create '" + Text(path) + "': " + error.message());
}

void RemoveTree(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

bool IsSymlink(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::is_symlink(path, error);
}

void EnsureNotSymlinkIfExists(const std::filesystem::path& path, std::string_view label) {
    std::error_code error;
    if (std::filesystem::exists(path, error) && IsSymlink(path))
        throw std::runtime_error(std::string(label) + ": '" + Text(path) + "' is a symbolic link");
}

struct ManagedPaths {
    std::filesystem::path data_root;
    std::filesystem::path package_root;
    std::filesystem::path installer_root;
    std::filesystem::path cache_root;
    std::filesystem::path staging_root;
    std::filesystem::path lock_path;
    std::filesystem::path final_dir;
    std::filesystem::path archive_path;
};

ManagedPaths BuildPaths(const PackageEnvironment& environment, const HipEpRuntimeRelease& release) {
    ManagedPaths paths;
    paths.data_root = environment(L"XDG_DATA_HOME");
    if (paths.data_root.empty()) {
        throw std::runtime_error(
            "cannot place the hip-ep install: neither XDG_DATA_HOME nor HOME is set. Set HIPEP_PKG_ROOT to an "
            "unzipped hip-ep package");
    }
    paths.package_root = paths.data_root / kManagedFolder;
    paths.installer_root = paths.data_root / kInstallerFolder;
    paths.cache_root = paths.installer_root / "cache";
    paths.staging_root = paths.installer_root / "staging";
    paths.lock_path = paths.installer_root / ("lock-" + release.version);
    paths.final_dir = paths.package_root / (std::string(kManagedPrefix) + release.version);
    paths.archive_path = paths.cache_root / release.archive_name;
    return paths;
}

std::string MarkerJson(const HipEpRuntimeRelease& release) {
    return nlohmann::json{{"schema", std::string(kMarkerSchema)},
                          {"owner", std::string(kMarkerOwner)},
                          {"version", release.version},
                          {"archive_sha256", release.sha256}}
        .dump(2);
}

void WriteMarker(const std::filesystem::path& root, const HipEpRuntimeRelease& release) {
    std::ofstream stream(root / kMarkerName, std::ios::binary | std::ios::trunc);
    stream << MarkerJson(release);
    if (!stream) throw std::runtime_error("failed to write the hip-ep install marker under '" + Text(root) + "'");
}

/// \return the version the marker under `root` claims for an install FastFlowLM made, or nothing
std::optional<std::string> ManagedVersion(const std::filesystem::path& root) {
    std::ifstream stream(root / kMarkerName, std::ios::binary);
    if (!stream) return std::nullopt;
    const nlohmann::json marker = nlohmann::json::parse(stream, nullptr, false);
    if (!marker.is_object()) return std::nullopt;
    if (marker.value("schema", std::string()) != kMarkerSchema) return std::nullopt;
    if (marker.value("owner", std::string()) != kMarkerOwner) return std::nullopt;
    return marker.value("version", std::string());
}

class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) : fd_(fd) {}
    ~UniqueFd() {
        if (fd_ >= 0) ::close(fd_);
    }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    UniqueFd& operator=(UniqueFd&& other) noexcept {
        if (this == &other) return *this;
        if (fd_ >= 0) ::close(fd_);
        fd_ = other.fd_;
        other.fd_ = -1;
        return *this;
    }
    bool valid() const noexcept { return fd_ >= 0; }

private:
    int fd_ = -1;
};

/// \brief the installer lock at `path`, or no descriptor while another process holds it
UniqueFd TryLock(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) throw std::runtime_error("failed to open installer lock '" + Text(path) + "': " + std::strerror(errno));
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) return UniqueFd(fd);
    ::close(fd);
    if (errno != EWOULDBLOCK) {
        throw std::runtime_error("failed to lock installer lock '" + Text(path) + "': " + std::strerror(errno));
    }
    return {};
}

UniqueFd AcquireLock(const ManagedPaths& paths, const Hooks& hooks) {
    EnsureDirectories(paths.installer_root, "installer root");
    const auto deadline = std::chrono::steady_clock::now() + hooks.lock_wait;
    bool reported_wait = false;
    for (;;) {
        if (UniqueFd lock = TryLock(paths.lock_path); lock.valid()) return lock;
        if (!reported_wait) {
            hooks.log("Waiting for another FLM process to finish installing hip-ep");
            reported_wait = true;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("timed out waiting for the hip-ep installer lock '" + Text(paths.lock_path) +
                                     "'");
        }
        std::this_thread::sleep_for(std::max(std::chrono::milliseconds(1), hooks.lock_poll));
    }
}

class ScopedCleanup {
public:
    explicit ScopedCleanup(std::filesystem::path path) : path_(std::move(path)) {}
    ~ScopedCleanup() {
        if (armed_) RemoveTree(path_);
    }
    void release() noexcept { armed_ = false; }

private:
    std::filesystem::path path_;
    bool armed_ = true;
};

std::optional<Package> FirstUsablePackage(const PackageSearch& search,
                                          std::optional<FileVersion> minimum_ep_version) {
    for (const PackageCandidate& candidate : search.candidates) {
        auto inspected = InspectPackage(candidate, minimum_ep_version);
        if (auto* package = std::get_if<Package>(&inspected)) return *package;
    }
    return std::nullopt;
}

Package InspectOrThrow(std::string source, const std::filesystem::path& root,
                       std::optional<FileVersion> minimum_ep_version) {
    auto inspected = InspectPackage({std::move(source), root}, minimum_ep_version);
    if (auto* package = std::get_if<Package>(&inspected)) return *package;
    throw std::runtime_error(std::get<std::string>(inspected));
}

std::string Sha256ForFile(const std::filesystem::path& path) {
    return download_utils::calculate_file_sha256(path.string());
}

bool ArchiveMatches(const ManagedPaths& paths, const Hooks& hooks) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(paths.archive_path, error)) return false;
    if (std::filesystem::file_size(paths.archive_path, error) != hooks.release.archive_size || error) return false;
    return Sha256ForFile(paths.archive_path) == hooks.release.sha256;
}

void EnsureSpaceBudget(const ManagedPaths& paths, const Hooks& hooks) {
    const std::filesystem::space_info info = hooks.space(paths.data_root);
    const std::uint64_t archive_need = ArchiveMatches(paths, hooks) ? 0 : hooks.release.archive_size;
    const std::uint64_t budget = hooks.release.expanded_size + archive_need + kInstallSafetyMargin;
    if (info.available < budget) {
        throw std::runtime_error("not enough free space under '" + Text(paths.data_root) +
                                 "' for the hip-ep install: need at least " + BytesText(budget) + ", have " +
                                 BytesText(info.available));
    }
}

bool EnsureArchiveCached(const ManagedPaths& paths, const Hooks& hooks) {
    EnsureDirectories(paths.cache_root, "installer cache");
    if (ArchiveMatches(paths, hooks)) {
        hooks.log("Reusing cached hip-ep archive " + Text(paths.archive_path));
        return true;
    }
    std::error_code error;
    std::filesystem::remove(paths.archive_path, error);
    const download_utils::DownloadRequest request{
        hooks.release.url,
        paths.archive_path,
        hooks.release.archive_size,
        download_utils::HashAlgorithm::Sha256,
        hooks.release.sha256,
    };
    hooks.log("Downloading hip-ep " + hooks.release.version + " (" + BytesText(hooks.release.archive_size) + ") to " +
              Text(paths.final_dir));
    if (!hooks.download(request, [](double) {})) return false;
    if (!ArchiveMatches(paths, hooks)) {
        throw std::runtime_error("cached hip-ep archive '" + Text(paths.archive_path) +
                                 "' did not match the pinned SHA-256 after download");
    }
    return true;
}

/// \brief use the archive's single wrapper directory when it holds the package
/// \note The hip-ep Linux zip has lib/ and bin/ at its top level, so it normally has no wrapper.
std::filesystem::path ExtractedRoot(const std::filesystem::path& staging) {
    std::error_code error;
    if (std::filesystem::is_directory(staging / "lib", error) || std::filesystem::is_directory(staging / "bin", error))
        return staging;
    std::vector<std::filesystem::path> entries;
    for (std::filesystem::directory_iterator it(staging, error), end; !error && it != end; it.increment(error))
        entries.push_back(it->path());
    if (entries.size() == 1 && std::filesystem::is_directory(entries.front(), error) && !IsSymlink(entries.front()))
        return entries.front();
    return staging;
}

std::filesystem::path UniqueChild(const std::filesystem::path& root, std::string_view prefix) {
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    return root / (std::string(prefix) + "-" + std::to_string(::getpid()) + "-" + std::to_string(ticks));
}

/// \brief remove a managed folder that no longer holds a usable package
void RemoveBrokenManagedTarget(const ManagedPaths& paths, const Hooks& hooks) {
    std::error_code error;
    if (!std::filesystem::exists(paths.final_dir, error)) return;
    EnsureNotSymlinkIfExists(paths.final_dir, "managed hip-ep package");
    if (ManagedVersion(paths.final_dir) != hooks.release.version) {
        throw std::runtime_error("refusing to replace '" + Text(paths.final_dir) +
                                 "' because it is not owned by FastFlowLM");
    }
    hooks.log("Removing broken managed hip-ep runtime " + Text(paths.final_dir));
    RemoveTree(paths.final_dir);
}

Package InstallManagedPackage(const PackageEnvironment& environment, const Hooks& hooks,
                              std::optional<FileVersion> minimum_ep_version) {
    const ManagedPaths paths = BuildPaths(environment, hooks.release);
    EnsureDirectories(paths.installer_root, "installer root");
    EnsureNotSymlinkIfExists(paths.package_root, "managed hip-ep root");
    EnsureNotSymlinkIfExists(paths.installer_root, "installer root");
    UniqueFd lock = AcquireLock(paths, hooks);

    // Another process may have finished the install while this one waited for the lock.
    if (auto package = FirstUsablePackage(SearchPackages(environment), minimum_ep_version)) return *package;

    EnsureDirectories(paths.package_root, "managed hip-ep root");
    RemoveBrokenManagedTarget(paths, hooks);
    EnsureSpaceBudget(paths, hooks);
    if (!EnsureArchiveCached(paths, hooks)) {
        throw std::runtime_error("failed to download hip-ep from " + hooks.release.url);
    }

    EnsureDirectories(paths.staging_root, "installer staging root");
    const std::filesystem::path staging = UniqueChild(paths.staging_root, "runtime");
    EnsureDirectories(staging, "installer staging");
    ScopedCleanup cleanup(staging);
    hooks.log("Extracting hip-ep " + hooks.release.version + " under " + Text(staging));
    hooks.extract_archive(paths.archive_path, staging);
    const std::filesystem::path root = ExtractedRoot(staging);
    WriteMarker(root, hooks.release);
    const std::string source = "$XDG_DATA_HOME/hip-ep/" + std::string(kManagedPrefix) + hooks.release.version;
    InspectOrThrow(source, root, hooks.release.minimum_ep_version);
    std::error_code error;
    std::filesystem::rename(root, paths.final_dir, error);
    if (error) {
        throw std::runtime_error("failed to move hip-ep into '" + Text(paths.final_dir) + "': " + error.message());
    }
    if (root == staging) cleanup.release();
    // The unpacked package is what is used from here on; the zip would only take space.
    std::filesystem::remove(paths.archive_path, error);
    hooks.log("Installed hip-ep " + hooks.release.version + " to " + Text(paths.final_dir));
    return InspectOrThrow(source, paths.final_dir, hooks.release.minimum_ep_version);
}

/// \return the exit status of `args`, or -1 when the program cannot be started
int RunTool(const std::vector<std::string>& args) {
    std::vector<char*> argv;
    for (const std::string& argument : args) argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    if (::posix_spawnp(&pid, argv.front(), nullptr, nullptr, argv.data(), environ) != 0) return -1;
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace

namespace testing {

void ExtractHipEpArchiveWithTar(const std::filesystem::path& archive, const std::filesystem::path& staging_root) {
    const std::string zip = archive.string();
    const std::string out = staging_root.string();
    const std::vector<std::vector<std::string>> tools{
        {"unzip", "-q", "-o", zip, "-d", out},
        {"bsdtar", "-xf", zip, "-C", out},
        {"python3", "-m", "zipfile", "-e", zip, out},
    };
    std::string tried;
    for (const std::vector<std::string>& tool : tools) {
        const int status = RunTool(tool);
        if (status == 0) return;
        tried += (tried.empty() ? "" : ", ") + tool.front() + (status < 0 ? " (not available)" : " (failed)");
    }
    throw std::runtime_error("failed to extract '" + zip + "' (tried " + tried +
                             "). Install unzip, for example: sudo apt install unzip");
}

}  // namespace testing

namespace {

Package EnsureWith(const PackageEnvironment& environment, const Hooks& hooks,
                   std::optional<FileVersion> model_minimum) {
    const PackageSearch search = SearchPackages(environment);
    // A package the user names is used as is: nothing else is tried and nothing is downloaded.
    if (!environment(L"HIPEP_PKG_ROOT").empty()) return FindPackage(search.candidates, search.notes, model_minimum);
    if (auto package = FirstUsablePackage(search, model_minimum)) return *package;
    try {
        return InstallManagedPackage(environment, hooks, model_minimum);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string("no usable hip-ep package, and installing hip-ep ") +
                                 hooks.release.version + " failed: " + error.what() +
                                 "\nOr unzip " + hooks.release.archive_name +
                                 " yourself and set HIPEP_PKG_ROOT to its root.");
    }
}

}  // namespace

Package EnsureHipEpPackage(const PackageEnvironment& environment, std::optional<FileVersion> model_minimum) {
    return EnsureWith(environment, ResolveHooks({}), model_minimum);
}

Package EnsureHipEpPackageForTest(const PackageEnvironment& environment, const HipEpInstallHooks& hooks,
                                  std::optional<FileVersion> model_minimum) {
    return EnsureWith(environment, ResolveHooks(hooks), model_minimum);
}

bool UninstallHipEpPackage(const PackageEnvironment& environment, const HipEpInstallHooks& raw_hooks) {
    const Hooks hooks = ResolveHooks(raw_hooks);
    if (const std::filesystem::path root = environment(L"HIPEP_PKG_ROOT"); !root.empty())
        hooks.log("Left the package HIPEP_PKG_ROOT names in place: " + Text(root));
    const ManagedPaths paths = BuildPaths(environment, hooks.release);
    std::error_code error;
    if (!std::filesystem::is_directory(paths.package_root, error) &&
        !std::filesystem::is_directory(paths.installer_root, error))
        return true;
    EnsureNotSymlinkIfExists(paths.package_root, "managed hip-ep root");
    EnsureNotSymlinkIfExists(paths.installer_root, "installer root");
    EnsureDirectories(paths.installer_root, "installer root");
    UniqueFd lock = TryLock(paths.lock_path);
    if (!lock.valid()) {
        hooks.log("Another FLM process is installing hip-ep; nothing was removed");
        return false;
    }
    bool clean = true;
    for (std::filesystem::directory_iterator it(paths.package_root, error), end; !error && it != end;
         it.increment(error)) {
        std::error_code entry_error;
        if (!it->is_directory(entry_error) || IsSymlink(it->path())) continue;
        if (!ManagedVersion(it->path())) {
            hooks.log("Left " + Text(it->path()) + " in place: flm did not install it");
            continue;
        }
        hooks.log("Removing " + Text(it->path()));
        RemoveTree(it->path());
        if (std::filesystem::exists(it->path(), entry_error)) clean = false;
    }
    RemoveTree(paths.cache_root);
    RemoveTree(paths.staging_root);
    std::filesystem::remove(paths.lock_path, error);
    std::filesystem::remove(paths.installer_root, error);
    std::filesystem::remove(paths.package_root, error);
    return clean;
}

}  // namespace flm::oga

#endif  // !_WIN32
