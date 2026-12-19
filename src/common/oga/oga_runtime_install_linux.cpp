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
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <gnu/libc-version.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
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

/// \note Linux packages carry no file version, so no minimum EP version is set. The version below
///       names the install folder (flm-0.5.6), so an installed flm-0.5.5 stays in use as it is.
///       The Windows installer pins its own release and is not changed here.
const HipEpRuntimeRelease& BuiltInRelease() {
    static const HipEpRuntimeRelease release{
        "0.5.6",
        "hipep_0.5.6_linux.zip",
        "https://github.com/ROCm/hip-ep/releases/download/v0.5.6/hipep_0.5.6_linux.zip",
        1020572745ULL,
        2260243441ULL,
        "aa9748ad633bfb852b3299bfbeac252b496030fcb3f7c2bbe1b4c3e95d429044",
        std::nullopt,
        // glibc of ubuntu-latest (Ubuntu 26.04), the host that builds the pinned archive.
        // Lower this in the same change that pins a zip built on an older distribution.
        "2.43",
        {},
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
    std::function<std::string()> glibc_version;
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
    resolved.glibc_version =
        hooks.glibc_version ? hooks.glibc_version : [] { return std::string(::gnu_get_libc_version()); };
    resolved.lock_wait = hooks.lock_wait;
    resolved.lock_poll = hooks.lock_poll;
    return resolved;
}

void EnsureDirectories(const std::filesystem::path& path, std::string_view label) {
    std::error_code error;
    for (int attempt = 0; attempt < 8; ++attempt) {
        error.clear();
        std::filesystem::create_directories(path, error);
        if (!error) return;
        // A concurrent uninstall may remove `path` (or a parent) between create_directories()'s
        // mkdir() and existence check, reporting EEXIST, ENOENT, or (on NFS) ESTALE even though no
        // non-directory blocks it. Retry only for those transient races.
        const bool transient = error == std::errc::file_exists || error == std::errc::no_such_file_or_directory
#ifdef ESTALE
                               || error == std::error_code(ESTALE, std::generic_category()) ||
                               error == std::error_code(ESTALE, std::system_category())
#endif
            ;
        if (!transient) break;
        std::error_code check_error;
        const auto status = std::filesystem::symlink_status(path, check_error);
        if (!check_error && status.type() != std::filesystem::file_type::not_found &&
            status.type() != std::filesystem::file_type::directory) {
            break;
        }
    }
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
    if (IsSymlink(path))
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
    const auto schema = marker.find("schema");
    const auto owner = marker.find("owner");
    const auto version = marker.find("version");
    if (schema == marker.end() || !schema->is_string() || *schema != kMarkerSchema) return std::nullopt;
    if (owner == marker.end() || !owner->is_string() || *owner != kMarkerOwner) return std::nullopt;
    if (version == marker.end() || !version->is_string()) return std::nullopt;
    const std::string value = version->get<std::string>();
    if (value.empty() || Text(root.filename()) != std::string(kManagedPrefix) + value) return std::nullopt;
    return value;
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

template <typename FlockFn>
int FlockNonBlockingWith(int fd, int operation, FlockFn&& flock_fn) {
    for (;;) {
        if (flock_fn(fd, operation | LOCK_NB) == 0) return 0;
        const int err = errno;
        if (err == EINTR) continue;
        if (err == EAGAIN || err == EWOULDBLOCK) return EWOULDBLOCK;
        return err;
    }
}

/// \return 0 on lock acquired, EWOULDBLOCK when held by another open file description,
///         or another positive errno on failure
int FlockNonBlocking(int fd, int operation) noexcept {
    return FlockNonBlockingWith(fd, operation, [](int locked_fd, int op) noexcept { return ::flock(locked_fd, op); });
}

/// \return whether a flock() failure indicates locking is unavailable/unsupported on the filesystem
bool IsBestEffortFlockError(int err) noexcept {
    switch (err) {
        case ENOLCK:
        case EOPNOTSUPP:
#if defined(ENOTSUP) && ENOTSUP != EOPNOTSUPP
        case ENOTSUP:
#endif
        case ENOSYS:
        case EINVAL:
            return true;
        default:
            return false;
    }
}

/// \brief the installer lock at `path`, or no descriptor while another process holds it
/// \note Uninstall removes lock files and then removes the empty installer directory. A process that
///       opened the file just before that would lock an inode no path names any more, while the next
///       process creates a new file and locks that one, so two processes would both hold "the" lock.
///       After locking, check that `path` still names the file that was locked, and lock the current
///       file when it does not. If a concurrent uninstall removed the parent directory before open(),
///       recreate it and retry.
UniqueFd TryLock(const std::filesystem::path& path) {
    constexpr int kAttempts = 64;
    const std::filesystem::path parent = path.parent_path();
    for (int attempt = 0; attempt < kAttempts; ++attempt) {
        int fd = -1;
        int open_err = 0;
        for (;;) {
            fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (fd >= 0) break;
            open_err = errno;
            if (open_err != EINTR) break;
        }
        if (fd < 0) {
            // A concurrent uninstall may rmdir() `parent` right before open() (or between retry
            // attempts after unlinking the lock file). Linux/POSIX returns ENOENT (NFS can return
            // ESTALE; macOS APFS can return EINVAL when rmdir races with O_CREAT).
            const bool parent_removed = open_err == ENOENT
#ifdef ESTALE
                                        || open_err == ESTALE
#endif
#ifdef __APPLE__
                                        || open_err == EINVAL
#endif
                ;
            if (parent_removed && !parent.empty() && attempt + 1 < kAttempts) {
                EnsureNotSymlinkIfExists(parent, "installer root");
                EnsureDirectories(parent, "installer root");
                continue;
            }
            throw std::runtime_error("failed to open installer lock '" + Text(path) + "': " + std::strerror(open_err));
        }
        const int err = FlockNonBlocking(fd, LOCK_EX);
        if (err == 0) {
            struct stat fd_stat{};
            struct stat path_stat{};
            if (::fstat(fd, &fd_stat) == 0 && ::lstat(path.c_str(), &path_stat) == 0 &&
                fd_stat.st_dev == path_stat.st_dev && fd_stat.st_ino == path_stat.st_ino) {
                return UniqueFd(fd);
            }
            ::close(fd);
            continue;
        }
        ::close(fd);
        if (err != EWOULDBLOCK) {
            throw std::runtime_error("failed to lock installer lock '" + Text(path) + "': " + std::strerror(err));
        }
        return {};
    }
    throw std::runtime_error("installer lock '" + Text(path) + "' was replaced " + std::to_string(kAttempts) +
                             " times while locking it");
}

/// \brief exclusive lock on a managed package's install marker, or no descriptor while a running
///        flm process holds a shared lock on it
UniqueFd TryLockUsageExclusive(const std::filesystem::path& root) {
    const std::filesystem::path marker = root / kMarkerName;
    // Prefer O_RDWR so NFSv4 flock emulation (which maps LOCK_EX to F_WRLCK) succeeds when the
    // marker is writable; fall back to O_RDONLY for local read-only files.
    int fd = ::open(marker.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0 && (errno == EACCES || errno == EROFS)) {
        fd = ::open(marker.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    }
    if (fd < 0) {
        const int open_err = errno;
        throw std::runtime_error("failed to open hip-ep usage lock '" + Text(marker) + "': " +
                                 std::strerror(open_err));
    }
    const int err = FlockNonBlocking(fd, LOCK_EX);
    if (err == 0) return UniqueFd(fd);
    ::close(fd);
    if (err != EWOULDBLOCK) {
        throw std::runtime_error("failed to lock hip-ep usage lock '" + Text(marker) + "': " + std::strerror(err));
    }
    return {};
}

std::optional<std::filesystem::path> CheckManagedRoot(const std::filesystem::path& candidate) {
    if (candidate.empty()) return std::nullopt;
    if (!IsSymlink(candidate) && ManagedVersion(candidate)) return candidate;
    std::error_code error;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(candidate, error);
    if (!error && !canonical.empty() && !IsSymlink(canonical) && ManagedVersion(canonical)) return canonical;
    return std::nullopt;
}

std::optional<std::filesystem::path> ManagedRootForBin(const std::filesystem::path& package_bin) {
    if (package_bin.empty()) return std::nullopt;
    std::filesystem::path normalized = package_bin.lexically_normal();
    if (normalized.filename().empty() && normalized.has_parent_path()) normalized = normalized.parent_path();
    if (auto root = CheckManagedRoot(normalized)) return root;
    const std::string leaf = Text(normalized.filename());
    if ((leaf == "lib" || leaf == "bin") && normalized.has_parent_path()) {
        if (auto root = CheckManagedRoot(normalized.parent_path())) return root;
    }
    std::error_code error;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(normalized, error);
    if (!error && !canonical.empty() && canonical != normalized) {
        const std::string canonical_leaf = Text(canonical.filename());
        if ((canonical_leaf == "lib" || canonical_leaf == "bin") && canonical.has_parent_path()) {
            if (auto root = CheckManagedRoot(canonical.parent_path())) return root;
        }
    }
    return std::nullopt;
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
    UniqueFd usage_lock = TryLockUsageExclusive(paths.final_dir);
    if (!usage_lock.valid()) {
        throw std::runtime_error("refusing to replace '" + Text(paths.final_dir) +
                                 "' because a running flm process is using it");
    }
    hooks.log("Removing broken managed hip-ep runtime " + Text(paths.final_dir));
    RemoveTree(paths.final_dir);
}

/// \brief major.minor of a glibc version string. A trailing suffix ("2.43.1", "2.43-0ubuntu2") is ignored.
std::optional<std::pair<int, int>> ParseGlibc(std::string_view text) {
    const auto dot = text.find('.');
    if (dot == std::string_view::npos || dot == 0) return std::nullopt;
    int major = 0;
    const char* const begin = text.data();
    const auto [major_end, major_error] = std::from_chars(begin, begin + dot, major);
    if (major_error != std::errc{} || major_end != begin + dot || major < 0) return std::nullopt;
    const char* const minor_begin = begin + dot + 1;
    const char* const end = begin + text.size();
    if (minor_begin == end) return std::nullopt;
    int minor = 0;
    const auto [minor_end, minor_error] = std::from_chars(minor_begin, end, minor);
    if (minor_error != std::errc{} || minor_end == minor_begin || minor < 0) return std::nullopt;
    return std::pair{major, minor};
}

bool GlibcSatisfies(std::string_view host, std::string_view required) {
    const auto host_version = ParseGlibc(host);
    const auto required_version = ParseGlibc(required);
    if (!host_version || !required_version) return false;
    if (host_version->first != required_version->first) return host_version->first > required_version->first;
    return host_version->second >= required_version->second;
}

/// \brief the host glibc is older than the archive needs. Its own type, so EnsureWith does not add
///        "unzip the archive yourself": that archive will not load on this host either.
class HostGlibcTooOld : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// \brief refuse the auto-install before any directory is created or any byte is downloaded
void EnsureGlibc(const Hooks& hooks) {
    if (!hooks.release.minimum_glibc || hooks.release.minimum_glibc->empty()) return;
    const std::string host = hooks.glibc_version();
    const std::string& required = *hooks.release.minimum_glibc;
    if (GlibcSatisfies(host, required)) return;
    throw HostGlibcTooOld("this hip-ep package needs glibc " + required +
                          " or newer; this host reports glibc '" + host +
                          "'. The automatic install on Linux supports Ubuntu 26.04 or later. On an older system, "
                          "such as Ubuntu 24.04, Ubuntu 25.10 or Debian 13, set HIPEP_PKG_ROOT to a hip-ep package "
                          "built for this host. The download was not started");
}

Package InstallManagedPackage(const PackageEnvironment& environment, const Hooks& hooks,
                              std::optional<FileVersion> minimum_ep_version) {
    EnsureGlibc(hooks);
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

/// \brief fallback ZIP extractor used when neither unzip nor bsdtar is available
/// \note `python3 -m zipfile -e` drops Unix mode bits from external_attr (making bin/* tools and
///       .so files non-executable) and turns symlinks into plain text files. This script preserves
///       Unix permissions (masked by umask), restores relative symlinks, and rejects traversal.
constexpr const char* kPythonExtractScript = R"py(
import os, shutil, stat, sys, zipfile

src = sys.argv[1]
os.makedirs(sys.argv[2], exist_ok=True)
dst = os.path.realpath(sys.argv[2])
umask = os.umask(0)
os.umask(umask)

def inside(path):
    return os.path.commonpath([dst, path]) == dst

with zipfile.ZipFile(src) as zf:
    for info in zf.infolist():
        name = info.filename
        if not name or os.path.isabs(name) or ".." in name.split("/"):
            raise RuntimeError(f"unsafe zip entry: {name}")
        norm = os.path.normpath(os.path.join(dst, name))
        if not inside(norm):
            raise RuntimeError(f"unsafe zip entry: {name}")
        if info.is_dir():
            target = os.path.realpath(norm)
            if not inside(target):
                raise RuntimeError(f"unsafe zip entry: {name}")
            os.makedirs(target, exist_ok=True)
            continue
        if norm == dst:
            raise RuntimeError(f"unsafe zip entry: {name}")
        parent = os.path.realpath(os.path.dirname(norm))
        if not inside(parent):
            raise RuntimeError(f"unsafe zip entry: {name}")
        os.makedirs(parent, exist_ok=True)
        target = os.path.join(parent, os.path.basename(norm))
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            link = zf.read(info).decode("utf-8")
            if os.path.isabs(link) or not inside(os.path.realpath(os.path.join(parent, link))):
                raise RuntimeError(f"unsafe zip symlink: {name} -> {link}")
            if os.path.islink(target) or (os.path.lexists(target) and not os.path.isdir(target)):
                os.unlink(target)
            os.symlink(link, target)
            continue
        if os.path.islink(target) or (os.path.lexists(target) and not os.path.isdir(target)):
            os.unlink(target)
        with zf.open(info) as src_f, open(target, "wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
        perm = (mode & 0o777) & ~umask
        if perm:
            os.chmod(target, perm)
)py";

}  // namespace

namespace testing {

void ExtractHipEpArchiveWithTar(const std::filesystem::path& archive, const std::filesystem::path& staging_root) {
    const std::string zip = archive.string();
    const std::string out = staging_root.string();
    const std::vector<std::vector<std::string>> tools{
        {"unzip", "-q", "-o", zip, "-d", out},
        {"bsdtar", "-xf", zip, "-C", out},
        {"python3", "-c", kPythonExtractScript, zip, out},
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

void ReportKept(const PackageEnvironment& environment, const std::vector<std::filesystem::path>& unowned,
                const Hooks& hooks) {
    if (const std::filesystem::path root = environment(L"HIPEP_PKG_ROOT"); !root.empty()) {
        hooks.log("Left the package HIPEP_PKG_ROOT names in place: " + Text(root));
    }
    for (const auto& folder : unowned) {
        hooks.log("Left " + Text(folder) + " in place: flm did not install it");
    }
}

void ScanManagedRoot(const std::filesystem::path& package_root,
                     std::vector<std::pair<std::string, std::filesystem::path>>& runtimes,
                     std::vector<std::filesystem::path>& unowned) {
    runtimes.clear();
    unowned.clear();
    std::error_code error;
    for (std::filesystem::directory_iterator it(package_root, error), end; !error && it != end; it.increment(error)) {
        std::error_code entry_error;
        if (!it->is_directory(entry_error)) continue;
        std::optional<std::string> version;
        if (!IsSymlink(it->path())) version = ManagedVersion(it->path());
        if (version) {
            runtimes.emplace_back(std::move(*version), it->path());
        } else if (std::filesystem::exists(it->path(), entry_error)) {
            unowned.push_back(it->path());
        }
    }
}

Package EnsureWith(const PackageEnvironment& environment, const Hooks& hooks,
                   std::optional<FileVersion> model_minimum) {
    const PackageSearch search = SearchPackages(environment);
    // A package the user names is used as is: nothing else is tried and nothing is downloaded.
    if (!environment(L"HIPEP_PKG_ROOT").empty()) return FindPackage(search.candidates, search.notes, model_minimum);
    if (auto package = FirstUsablePackage(search, model_minimum)) return *package;
    try {
        return InstallManagedPackage(environment, hooks, model_minimum);
    } catch (const HostGlibcTooOld& error) {
        throw std::runtime_error(std::string("no usable hip-ep package, and installing hip-ep ") +
                                 hooks.release.version + " failed: " + error.what());
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string("no usable hip-ep package, and installing hip-ep ") +
                                 hooks.release.version + " failed: " + error.what() +
                                 "\nOr unzip " + hooks.release.archive_name +
                                 " yourself and set HIPEP_PKG_ROOT to its root.");
    }
}

}  // namespace

HipEpUsageLock::~HipEpUsageLock() { reset(); }

void HipEpUsageLock::reset() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

HipEpUsageLock AcquireHipEpUsageLockForTest(const std::filesystem::path& package_bin,
                                            const HipEpUsageLockHooks& hooks) {
    const auto warn = [&](std::string_view text) {
        if (hooks.warn) {
            hooks.warn(text);
        } else {
            header_print("WARNING", text);
        }
    };
    const auto root = ManagedRootForBin(package_bin);
    if (!root) return {};
    const std::filesystem::path marker = *root / kMarkerName;
    const int fd = hooks.open_marker ? hooks.open_marker(marker)
                                     : ::open(marker.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        const int err = errno;
        if (err == ENOENT) {
            throw std::runtime_error("hip-ep at '" + Text(*root) + "' was removed while loading");
        }
        warn("could not open hip-ep usage lock '" + Text(marker) + "': " + std::strerror(err) +
             "; continuing without usage lock (a concurrent `flm uninstall hipep` will not detect this process)");
        return {};
    }
    const int err =
        hooks.flock_file ? FlockNonBlockingWith(fd, LOCK_SH, hooks.flock_file) : FlockNonBlocking(fd, LOCK_SH);
    if (err != 0) {
        ::close(fd);
        if (err == EWOULDBLOCK) {
            throw std::runtime_error("hip-ep at '" + Text(*root) +
                                     "' is being uninstalled; run again once uninstall finishes");
        }
        if (IsBestEffortFlockError(err)) {
            warn("could not lock hip-ep usage lock '" + Text(marker) + "': " + std::strerror(err) +
                 "; continuing without usage lock (a concurrent `flm uninstall hipep` will not detect this process)");
            return {};
        }
        throw std::runtime_error("failed to lock hip-ep usage lock '" + Text(marker) + "': " + std::strerror(err));
    }
    struct stat fd_stat{};
    struct stat path_stat{};
    if (::fstat(fd, &fd_stat) != 0 || ::lstat(marker.c_str(), &path_stat) != 0 ||
        fd_stat.st_dev != path_stat.st_dev || fd_stat.st_ino != path_stat.st_ino) {
        ::close(fd);
        throw std::runtime_error("hip-ep at '" + Text(*root) + "' was removed while loading");
    }
    return HipEpUsageLock(fd);
}

HipEpUsageLock AcquireHipEpUsageLock(const std::filesystem::path& package_bin) {
    return AcquireHipEpUsageLockForTest(package_bin, {});
}

std::string BuiltInHipEpVersion() {
    const HipEpRuntimeRelease& release = BuiltInRelease();
    return release.minimum_ep_version ? VersionText(*release.minimum_ep_version) : release.version;
}

Package EnsureHipEpPackage(const PackageEnvironment& environment, std::optional<FileVersion> model_minimum) {
    return EnsureWith(environment, ResolveHooks({}), model_minimum);
}

Package EnsureHipEpPackageForTest(const PackageEnvironment& environment, const HipEpInstallHooks& hooks,
                                  std::optional<FileVersion> model_minimum) {
    return EnsureWith(environment, ResolveHooks(hooks), model_minimum);
}

bool UninstallHipEpPackage(const PackageEnvironment& environment, const HipEpInstallHooks& raw_hooks) {
    const Hooks hooks = ResolveHooks(raw_hooks);
    const ManagedPaths paths = BuildPaths(environment, hooks.release);
    EnsureNotSymlinkIfExists(paths.package_root, "managed hip-ep root");
    EnsureNotSymlinkIfExists(paths.installer_root, "installer root");
    EnsureNotSymlinkIfExists(paths.cache_root, "installer cache root");
    EnsureNotSymlinkIfExists(paths.staging_root, "installer staging root");

    std::vector<std::pair<std::string, std::filesystem::path>> runtimes;
    std::vector<std::filesystem::path> unowned;
    ScanManagedRoot(paths.package_root, runtimes, unowned);
    std::error_code error;
    const bool had_installer_files = std::filesystem::exists(paths.installer_root, error);
    if (runtimes.empty() && !had_installer_files) {
        hooks.log("No hip-ep that flm installed is under " + Text(paths.package_root));
        ReportKept(environment, unowned, hooks);
        return true;
    }

    // Lock order: installer locks (sorted by version), then per-package usage locks (sorted by
    // version/path). Every lock attempt is non-blocking so uninstall never deadlocks.
    std::set<std::string> versions{hooks.release.version};
    for (const auto& [version, root] : runtimes) versions.insert(version);
    for (std::filesystem::directory_iterator it(paths.installer_root, error), end; !error && it != end;
         it.increment(error)) {
        std::error_code entry_error;
        if (!it->is_regular_file(entry_error) || IsSymlink(it->path())) continue;
        const std::string name = Text(it->path().filename());
        if (name.rfind("lock-", 0) == 0 && name.size() > 5) versions.insert(name.substr(5));
    }
    EnsureDirectories(paths.installer_root, "installer root");
    std::vector<std::filesystem::path> lock_files;
    std::vector<UniqueFd> installer_locks;
    // The lock files this call created or took are removed while their locks are still held (TryLock
    // re-checks the path after locking, so a process that raced with the removal locks the new file).
    // A refused uninstall removes them too (and the installer root if it is now empty), so it leaves
    // nothing behind.
    const auto drop_installer_locks = [&] {
        std::error_code remove_error;
        for (const auto& lock_file : lock_files) std::filesystem::remove(lock_file, remove_error);
        installer_locks.clear();
        if (!lock_files.empty()) std::filesystem::remove(paths.installer_root, remove_error);
    };
    const auto lock_installer = [&](const std::string& version) {
        std::filesystem::path lock_file = paths.installer_root / ("lock-" + version);
        UniqueFd lock = TryLock(lock_file);
        if (!lock.valid()) {
            hooks.log("Another flm process is installing or uninstalling hip-ep " + version +
                      ", so nothing was removed. Run `flm uninstall hipep` again when it is done");
            return false;
        }
        lock_files.push_back(std::move(lock_file));
        installer_locks.push_back(std::move(lock));
        return true;
    };
    for (const std::string& version : versions) {
        if (!lock_installer(version)) {
            drop_installer_locks();
            return false;
        }
    }

    // Re-scan under the installer locks in case an install or another uninstall changed
    // package_root before we acquired them. If we discover and lock an additional version,
    // re-scan once more so every runtime we touch was observed while holding its installer lock.
    for (;;) {
        ScanManagedRoot(paths.package_root, runtimes, unowned);
        std::sort(runtimes.begin(), runtimes.end());
        bool locked_more = false;
        for (const auto& [version, root] : runtimes) {
            if (versions.insert(version).second) {
                if (!lock_installer(version)) {
                    drop_installer_locks();
                    return false;
                }
                locked_more = true;
            }
        }
        if (!locked_more) break;
    }

    // Refuse before removing anything if a running flm process holds a shared lock on any managed
    // package. Keep the exclusive usage locks until the package is out of discovery, so a concurrent
    // flm cannot open a package while it is being moved.
    std::vector<UniqueFd> usage_locks;
    usage_locks.reserve(runtimes.size());
    for (const auto& [version, root] : runtimes) {
        UniqueFd usage_lock = TryLockUsageExclusive(root);
        if (!usage_lock.valid()) {
            hooks.log("hip-ep " + version +
                      " is in use by a running flm process, so nothing was removed. Stop that process "
                      "and run `flm uninstall hipep` again");
            drop_installer_locks();
            return false;
        }
        usage_locks.push_back(std::move(usage_lock));
    }

    bool clean = true;
    for (std::size_t index = 0; index < runtimes.size(); ++index) {
        const auto& [version, root] = runtimes[index];
        hooks.log("Removing " + Text(root));
        // Rename out of discovery first so concurrent flm processes never see a half-deleted tree.
        EnsureDirectories(paths.staging_root, "installer staging root");
        const std::filesystem::path staged = UniqueChild(paths.staging_root, "uninstall-" + version);
        std::error_code move_error;
        std::filesystem::rename(root, staged, move_error);
        if (move_error) {
            RemoveTree(root);
        } else {
            // The package is out of discovery now. Release its usage lock (the open marker) before
            // deleting it: on NFS, deleting a file this process still holds open leaves a .nfsXXXX file
            // in its directory, which then cannot be removed, and uninstall would report a failure.
            // A loader that opened the marker earlier is turned away by AcquireHipEpUsageLock, whose
            // check finds that the marker's path no longer names the file it locked.
            usage_locks[index] = UniqueFd();
            RemoveTree(staged);
        }
        std::error_code check_error;
        if (std::filesystem::exists(root, check_error)) clean = false;
    }
    std::error_code remove_error;
    std::filesystem::remove_all(paths.cache_root, remove_error);
    if (remove_error) clean = false;
    remove_error.clear();
    std::filesystem::remove_all(paths.staging_root, remove_error);
    if (remove_error) clean = false;
    usage_locks.clear();
    std::filesystem::remove(paths.package_root, error);
    drop_installer_locks();
    ReportKept(environment, unowned, hooks);
    if (!clean) return false;
    hooks.log("Models stay installed; `flm remove <model_tag>` removes one. Loading an oga-hipep model installs "
              "hip-ep again when flm finds no other package");
    return true;
}

}  // namespace flm::oga

#endif  // !_WIN32
