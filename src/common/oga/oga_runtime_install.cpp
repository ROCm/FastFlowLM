// Copyright (c) 2026 Advanced Micro Devices, Inc.

// Windows only: the hip-ep installer (LOCALAPPDATA, tar via CreateProcess). Linux uses
// oga_runtime_install_linux.cpp under $XDG_DATA_HOME/hip-ep (or HIPEP_PKG_ROOT).
#ifdef _WIN32

#include "oga_runtime_install.hpp"

#include "utils/debug_utils.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <system_error>
#include <utility>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace flm::oga {
namespace {

constexpr const wchar_t* kLocalAppDataVariable = L"LOCALAPPDATA";
constexpr std::string_view kManagedFolder = "hip-ep";
constexpr std::string_view kInstallerFolder = "hip-ep-install";
constexpr std::string_view kCacheFolder = "cache";
constexpr std::string_view kLockFolder = "locks";
constexpr std::string_view kStagingFolder = "staging";
constexpr std::string_view kQuarantineFolder = "quarantine";
constexpr std::string_view kManagedPrefix = "flm-";
constexpr std::string_view kMarkerName = ".flm-hipep-install.json";
constexpr std::string_view kMarkerSchema = "flm-hipep-install/v1";
constexpr std::string_view kMarkerOwner = "FastFlowLM";
constexpr std::uint64_t kInstallSafetyMargin = 64ULL * 1024ULL * 1024ULL;

const HipEpRuntimeRelease& BuiltInRelease() {
    // hip-ep v0.5.7, which ships onnxruntime-genai 0.20.0. Its hipgpu.dll states 0.5.7.0, and that
    // is the minimum: a machine with an older package downloads this one into flm-0.5.7 at its
    // next oga-hipep load, and uses an installed one only when the download fails
    // (InstallManagedPackage).
    static const HipEpRuntimeRelease release{
        "0.5.7",
        "amdgpu-0.5.7.zip",
        "https://github.com/ROCm/hip-ep/releases/download/v0.5.7/amdgpu-0.5.7.zip",
        155444567ULL,
        391689956ULL,
        "36a0c1c4553cc6c225e98dad82077bf81ecc3da38085415613d139a6d6ca56ea",
        FileVersion{0, 5, 7, 0},
        std::nullopt,
        // hip-ep v0.5.6 (hipgpu.dll 0.5.6.0) crashes on a prompt with two images and changes greedy
        // output (#1586 to #1589). The minimum already keeps discovery from choosing it; this
        // entry makes the fallback after a failed download prefer any other installed package.
        {FileVersion{0, 5, 6, 0}},
    };
    return release;
}

std::string Text(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return std::string(utf8.begin(), utf8.end());
}

std::string BytesText(std::uint64_t bytes) {
    std::ostringstream stream;
    stream << (bytes >> 20) << " MiB";
    return stream.str();
}

bool PathFitsAnsi(const std::filesystem::path& path) {
    if (GetACP() == CP_UTF8) return true;
    BOOL used_default = FALSE;
    const std::wstring wide = path.native();
    const int needed = WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, wide.c_str(), -1, nullptr, 0, nullptr,
                                           &used_default);
    return needed > 0 && !used_default;
}

std::optional<std::filesystem::path> ShortPath(const std::filesystem::path& path) {
    const DWORD needed = GetShortPathNameW(path.c_str(), nullptr, 0);
    if (needed == 0) return std::nullopt;
    std::wstring short_name(needed, L'\0');
    const DWORD written = GetShortPathNameW(path.c_str(), short_name.data(), needed);
    if (written == 0) return std::nullopt;
    short_name.resize(written);
    return std::filesystem::path(short_name);
}

std::optional<std::filesystem::path> DefaultDownloadPath(const std::filesystem::path& path) {
    if (PathFitsAnsi(path)) return path;
    if (auto parent = ShortPath(path.parent_path())) {
        const std::filesystem::path alias = *parent / path.filename();
        if (PathFitsAnsi(alias)) return alias;
    }
    return std::nullopt;
}

std::string WindowsMessage(DWORD error) {
    return std::error_code(static_cast<int>(error), std::system_category()).message();
}

bool Exists(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::exists(path, error);
}

void EnsureDirectories(const std::filesystem::path& path, std::string_view label) {
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) throw std::runtime_error(std::string(label) + ": failed to create '" + Text(path) + "': " +
                                        error.message());
}

void RemoveTree(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::remove_all(path, error);
}

bool IsReparsePoint(const std::filesystem::path& path) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES) return false;
    return (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
}

void EnsureNotReparseIfExists(const std::filesystem::path& path, std::string_view label) {
    if (Exists(path) && IsReparsePoint(path))
        throw std::runtime_error(std::string(label) + ": '" + Text(path) + "' is a reparse point");
}

struct ManagedPaths {
    std::filesystem::path local_app_data;
    std::filesystem::path package_root;
    std::filesystem::path installer_root;
    std::filesystem::path cache_root;
    std::filesystem::path lock_root;
    std::filesystem::path staging_root;
    std::filesystem::path quarantine_root;
    std::filesystem::path final_dir;
    std::filesystem::path archive_path;
    std::filesystem::path lock_path;
};

ManagedPaths BuildPaths(const PackageEnvironment& environment, const HipEpRuntimeRelease& release) {
    const std::filesystem::path local_app_data = environment(kLocalAppDataVariable);
    if (local_app_data.empty()) {
        throw std::runtime_error("%LOCALAPPDATA% is not set, so flm cannot auto-install hip-ep");
    }
    ManagedPaths paths;
    paths.local_app_data = local_app_data;
    paths.package_root = local_app_data / kManagedFolder;
    paths.installer_root = local_app_data / kInstallerFolder;
    paths.cache_root = paths.installer_root / kCacheFolder;
    paths.lock_root = paths.installer_root / kLockFolder;
    paths.staging_root = paths.installer_root / kStagingFolder;
    paths.quarantine_root = paths.installer_root / kQuarantineFolder;
    const std::string final_name = std::string(kManagedPrefix) + release.version;
    paths.final_dir = paths.package_root / final_name;
    paths.archive_path = paths.cache_root / release.archive_name;
    paths.lock_path = paths.lock_root / (release.version + ".lock");
    return paths;
}

std::string MarkerJson(const HipEpRuntimeRelease& release) {
    const nlohmann::json marker = {
        {"owner", kMarkerOwner},
        {"schema", kMarkerSchema},
        {"runtime", "hip-ep"},
        {"version", release.version},
        {"archive_sha256", release.sha256},
    };
    return marker.dump(2);
}

/// \brief the hip-ep version flm installed in `root`: the one its marker states, when `root` is
///        named for it
std::optional<std::string> ManagedVersion(const std::filesystem::path& root) {
    std::ifstream stream(root / kMarkerName, std::ios::binary);
    if (!stream.is_open()) return std::nullopt;
    nlohmann::json marker;
    try {
        stream >> marker;
        std::string version = marker.value("version", "");
        if (marker.value("owner", "") == kMarkerOwner && marker.value("schema", "") == kMarkerSchema &&
            marker.value("runtime", "") == "hip-ep" && !version.empty() &&
            Text(root.filename()) == std::string(kManagedPrefix) + version) {
            return version;
        }
    } catch (...) {
    }
    return std::nullopt;
}

/// \note The archive is not compared: flm releases may pin different archives of one hip-ep
///       version, and each must be able to repair what another installed.
bool IsManagedInstall(const std::filesystem::path& root, const HipEpRuntimeRelease& release) {
    return ManagedVersion(root) == release.version;
}

void WriteMarker(const std::filesystem::path& root, const HipEpRuntimeRelease& release) {
    std::ofstream stream(root / kMarkerName, std::ios::binary | std::ios::trunc);
    if (!stream.is_open())
        throw std::runtime_error("failed to write installer marker under '" + Text(root) + "'");
    stream << MarkerJson(release);
    if (!stream.good())
        throw std::runtime_error("failed to finish installer marker under '" + Text(root) + "'");
}

struct Hooks {
    HipEpRuntimeRelease release;
    std::function<bool(const download_utils::DownloadRequest&, std::function<void(double)>)> download;
    std::function<void(const std::filesystem::path&, const std::filesystem::path&)> extract_archive;
    std::function<std::optional<std::filesystem::path>(const std::filesystem::path&)> download_path;
    std::function<std::filesystem::space_info(const std::filesystem::path&)> space;
    std::function<void(std::string_view)> log;
    std::function<void(std::string_view)> warn;
    std::chrono::milliseconds lock_wait;
    std::chrono::milliseconds lock_poll;
};

Hooks ResolveHooks(const HipEpInstallHooks& hooks) {
    Hooks resolved;
    resolved.release = hooks.release.value_or(BuiltInRelease());
    resolved.download = hooks.download ? hooks.download : download_utils::download_file_atomic;
    resolved.extract_archive = hooks.extract_archive ? hooks.extract_archive : testing::ExtractHipEpArchiveWithTar;
    resolved.download_path = hooks.download_path ? hooks.download_path : DefaultDownloadPath;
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
    resolved.warn = hooks.warn ? hooks.warn : [](std::string_view text) { header_print("WARNING", text); };
    resolved.lock_wait = hooks.lock_wait;
    resolved.lock_poll = hooks.lock_poll;
    return resolved;
}

class ScopedCleanup {
public:
    explicit ScopedCleanup(std::filesystem::path path) : path_(std::move(path)) {}
    ~ScopedCleanup() {
        if (!armed_) return;
        RemoveTree(path_);
    }
    void release() noexcept { armed_ = false; }

private:
    std::filesystem::path path_;
    bool armed_ = true;
};

class UniqueHandle {
public:
    UniqueHandle() = default;
    explicit UniqueHandle(HANDLE handle) : handle_(handle) {}
    ~UniqueHandle() {
        if (valid()) CloseHandle(handle_);
    }
    UniqueHandle(const UniqueHandle&) = delete;
    UniqueHandle& operator=(const UniqueHandle&) = delete;
    UniqueHandle(UniqueHandle&& other) noexcept : handle_(other.handle_) { other.handle_ = nullptr; }
    UniqueHandle& operator=(UniqueHandle&& other) noexcept {
        if (this == &other) return *this;
        if (valid()) CloseHandle(handle_);
        handle_ = other.handle_;
        other.handle_ = nullptr;
        return *this;
    }
    HANDLE get() const noexcept { return handle_; }
    bool valid() const noexcept { return handle_ && handle_ != INVALID_HANDLE_VALUE; }

private:
    HANDLE handle_ = nullptr;
};

/// \brief the installer lock at `path`, or no handle while another process holds it
UniqueHandle TryLock(const std::filesystem::path& path) {
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (handle != INVALID_HANDLE_VALUE) return UniqueHandle(handle);
    const DWORD error = GetLastError();
    if (error != ERROR_SHARING_VIOLATION && error != ERROR_ACCESS_DENIED) {
        throw std::runtime_error("failed to open installer lock '" + Text(path) + "': " + WindowsMessage(error));
    }
    return {};
}

UniqueHandle AcquireLock(const ManagedPaths& paths, const Hooks& hooks) {
    EnsureDirectories(paths.lock_root, "installer lock");
    const ULONGLONG deadline = GetTickCount64() + static_cast<ULONGLONG>(hooks.lock_wait.count());
    bool reported_wait = false;
    for (;;) {
        if (UniqueHandle lock = TryLock(paths.lock_path); lock.valid()) return lock;
        if (!reported_wait) {
            hooks.log("Waiting for another FLM process to finish installing hip-ep");
            reported_wait = true;
        }
        if (GetTickCount64() >= deadline) {
            throw std::runtime_error("timed out waiting for the hip-ep installer lock '" + Text(paths.lock_path) +
                                     "'");
        }
        Sleep(static_cast<DWORD>(std::max<std::int64_t>(1, hooks.lock_poll.count())));
    }
}

bool SameVersion(FileVersion a, FileVersion b) { return AtLeast(a, b) && AtLeast(b, a); }

/// \brief whether discovery passes over `package`: its hip-ep is one of `skipped`, and
///        `minimum_ep_version` (a model's minimum among them) does not ask for that version or later
bool Skipped(const Package& package, std::optional<FileVersion> minimum_ep_version,
             const std::vector<FileVersion>& skipped) {
    if (!package.ep_version) return false;
    for (const FileVersion version : skipped) {
        if (!SameVersion(*package.ep_version, version)) continue;
        if (!minimum_ep_version || !AtLeast(*minimum_ep_version, version)) return true;
    }
    return false;
}

std::optional<Package> FirstUsablePackage(const PackageSearch& search,
                                          std::optional<FileVersion> minimum_ep_version,
                                          const std::vector<FileVersion>& skipped = {}) {
    for (const PackageCandidate& candidate : search.candidates) {
        auto inspected = InspectPackage(candidate, minimum_ep_version);
        auto* package = std::get_if<Package>(&inspected);
        if (package && !Skipped(*package, minimum_ep_version, skipped)) return *package;
    }
    return std::nullopt;
}

std::filesystem::path NarrowPathOrThrow(const std::filesystem::path& path, const Hooks& hooks) {
    const std::optional<std::filesystem::path> chosen = hooks.download_path(path);
    if (!chosen) {
        throw std::runtime_error("the cache path '" + Text(path) +
                                 "' cannot be represented for the shared downloader, and no short-path alias is "
                                 "available. Set HIPEP_PKG_ROOT to a manually extracted hip-ep package");
    }
    return *chosen;
}

std::string Sha256ForFile(const std::filesystem::path& path, const Hooks& hooks) {
    return download_utils::calculate_file_sha256(NarrowPathOrThrow(path, hooks).string());
}

bool ArchiveMatches(const ManagedPaths& paths, const Hooks& hooks) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(paths.archive_path, error)) return false;
    if (std::filesystem::file_size(paths.archive_path, error) != hooks.release.archive_size || error) return false;
    return Sha256ForFile(paths.archive_path, hooks) == hooks.release.sha256;
}

void EnsureSpaceBudget(const ManagedPaths& paths, const Hooks& hooks) {
    const std::filesystem::space_info info = hooks.space(paths.local_app_data);
    const std::uint64_t archive_need = ArchiveMatches(paths, hooks) ? 0 : hooks.release.archive_size;
    const std::uint64_t budget = hooks.release.expanded_size + archive_need + kInstallSafetyMargin;
    if (info.available < budget) {
        throw std::runtime_error("not enough free space under %LOCALAPPDATA% for hip-ep install: need at least " +
                                 BytesText(budget) + ", have " + BytesText(info.available));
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
        NarrowPathOrThrow(paths.archive_path, hooks),
        hooks.release.archive_size,
        download_utils::HashAlgorithm::Sha256,
        hooks.release.sha256,
    };
    hooks.log("Downloading hip-ep " + hooks.release.version + " (" + BytesText(hooks.release.archive_size) +
              ") to " + Text(paths.final_dir));
    if (!hooks.download(request, [](double) {})) return false;
    if (!ArchiveMatches(paths, hooks)) {
        throw std::runtime_error("cached hip-ep archive '" + Text(paths.archive_path) +
                                 "' did not match the pinned SHA-256 after download");
    }
    return true;
}

/// \brief the folder of a package's DLLs, as InspectPackage picks it: its bin directory, or its
///        root when it has none
std::filesystem::path DllFolder(const std::filesystem::path& root) {
    std::error_code error;
    return std::filesystem::is_directory(root / "bin", error) ? root / "bin" : root;
}

/// \brief use the archive's single wrapper directory when it contains the package
/// \note When the single directory is bin, or files are at the top level, use staging instead.
std::filesystem::path ExtractedRoot(const std::filesystem::path& staging) {
    std::vector<std::filesystem::path> entries;
    std::error_code error;
    for (std::filesystem::directory_iterator it(staging, error), end; !error && it != end; it.increment(error))
        entries.push_back(it->path());
    if (entries.size() != 1 || DllFolder(staging) != staging || IsReparsePoint(entries.front())) return staging;
    return std::filesystem::is_directory(entries.front(), error) ? entries.front() : staging;
}

/// \brief what hipgpu.dll needs beside the DLLs InspectPackage checks, all beside them
void ValidateArchiveLayout(const std::filesystem::path& root) {
    const std::filesystem::path bin = DllFolder(root);
    const std::array<std::filesystem::path, 3> required{
        bin / "amdhip64_7.dll",
        bin / "hipblaslt.dll",
        bin / "hipblaslt" / "library",
    };
    for (const auto& path : required) {
        std::error_code error;
        const bool ok = path.has_extension() ? std::filesystem::is_regular_file(path, error)
                                             : std::filesystem::is_directory(path, error);
        if (!ok) throw std::runtime_error("extracted hip-ep archive is missing '" + Text(path) + "'");
    }
}

Package InspectOrThrow(std::string source, const std::filesystem::path& root,
                       std::optional<FileVersion> minimum_ep_version) {
    auto inspected = InspectPackage({std::move(source), root}, minimum_ep_version);
    if (auto* package = std::get_if<Package>(&inspected)) return *package;
    throw std::runtime_error(std::get<std::string>(inspected));
}

std::filesystem::path UniqueChild(const std::filesystem::path& root, std::string_view prefix) {
    const DWORD pid = GetCurrentProcessId();
    const DWORD ticks = GetTickCount();
    return root / (std::string(prefix) + "-" + std::to_string(pid) + "-" + std::to_string(ticks));
}

void PrepareExistingTarget(const ManagedPaths& paths, const Hooks& hooks) {
    EnsureDirectories(paths.package_root, "managed hip-ep root");
    EnsureNotReparseIfExists(paths.package_root, "managed hip-ep root");
    if (!Exists(paths.final_dir)) return;
    EnsureNotReparseIfExists(paths.final_dir, "managed hip-ep package");
    if (!IsManagedInstall(paths.final_dir, hooks.release)) {
        throw std::runtime_error("refusing to replace '" + Text(paths.final_dir) +
                                 "' because it is not owned by FastFlowLM");
    }
    EnsureDirectories(paths.quarantine_root, "installer quarantine");
    const std::filesystem::path quarantine = UniqueChild(paths.quarantine_root, "broken-runtime");
    std::error_code error;
    std::filesystem::rename(paths.final_dir, quarantine, error);
    if (error) {
        throw std::runtime_error("failed to quarantine broken managed runtime '" + Text(paths.final_dir) + "': " +
                                 error.message());
    }
    hooks.log("Quarantined broken managed hip-ep runtime to " + Text(quarantine));
}

Package InstallManagedPackage(const PackageEnvironment& environment, const Hooks& hooks,
                              FileVersion fallback_minimum) {
    const ManagedPaths paths = BuildPaths(environment, hooks.release);
    EnsureDirectories(paths.installer_root, "installer root");
    EnsureNotReparseIfExists(paths.package_root, "managed hip-ep root");
    EnsureNotReparseIfExists(paths.installer_root, "installer root");
    EnsureNotReparseIfExists(paths.cache_root, "installer cache root");
    EnsureNotReparseIfExists(paths.lock_root, "installer lock root");
    EnsureNotReparseIfExists(paths.staging_root, "installer staging root");
    EnsureNotReparseIfExists(paths.quarantine_root, "installer quarantine root");
    EnsureNotReparseIfExists(paths.final_dir, "managed hip-ep package");
    EnsureNotReparseIfExists(paths.archive_path, "installer archive");
    EnsureNotReparseIfExists(std::filesystem::path(paths.archive_path.native() + L".part"), "installer archive part");
    UniqueHandle lock = AcquireLock(paths, hooks);

    if (auto package = FirstUsablePackage(SearchPackages(environment), hooks.release.minimum_ep_version,
                                          hooks.release.skipped_ep_versions)) {
        return *package;
    }

    PrepareExistingTarget(paths, hooks);
    EnsureSpaceBudget(paths, hooks);
    if (!EnsureArchiveCached(paths, hooks)) {
        // A version the release passes over is used only when no other installed package qualifies.
        const PackageSearch search = SearchPackages(environment);
        auto installed = FirstUsablePackage(search, fallback_minimum, hooks.release.skipped_ep_versions);
        if (!installed) installed = FirstUsablePackage(search, fallback_minimum);
        if (installed) {
            hooks.log("hip-ep " + hooks.release.version + " download failed; using installed hip-ep " +
                      VersionText(*installed->ep_version) + " from '" + Text(installed->bin) + "'");
            return std::move(*installed);
        }
        throw std::runtime_error("failed to download hip-ep from " + hooks.release.url);
    }

    EnsureDirectories(paths.staging_root, "installer staging root");
    const std::filesystem::path staging = UniqueChild(paths.staging_root, "runtime");
    EnsureDirectories(staging, "installer staging");
    ScopedCleanup cleanup(staging);
    hooks.log("Extracting hip-ep " + hooks.release.version + " under " + Text(staging));
    hooks.extract_archive(paths.archive_path, staging);
    const std::filesystem::path root = ExtractedRoot(staging);
    ValidateArchiveLayout(root);
    WriteMarker(root, hooks.release);
    Package staged = InspectOrThrow("%LOCALAPPDATA%\\hip-ep\\" + std::string(kManagedPrefix) + hooks.release.version,
                                    root, hooks.release.minimum_ep_version);
    std::error_code error;
    std::filesystem::rename(root, paths.final_dir, error);
    if (error) {
        throw std::runtime_error("failed to move hip-ep into '" + Text(paths.final_dir) + "': " + error.message());
    }
    if (root == staging) cleanup.release();
    hooks.log("Installed hip-ep " + hooks.release.version + " to " + Text(paths.final_dir));
    return InspectOrThrow(std::move(staged.source), paths.final_dir, hooks.release.minimum_ep_version);
}

std::wstring QuoteForCreateProcess(std::wstring_view value) {
    std::wstring quoted;
    quoted.push_back(L'"');
    std::size_t slashes = 0;
    for (const wchar_t ch : value) {
        if (ch == L'\\') {
            ++slashes;
            quoted.push_back(ch);
            continue;
        }
        if (ch == L'"') quoted.append(slashes, L'\\');
        slashes = 0;
        if (ch == L'"') quoted.push_back(L'\\');
        quoted.push_back(ch);
    }
    quoted.append(slashes, L'\\');
    quoted.push_back(L'"');
    return quoted;
}

std::filesystem::path SystemTar() {
    std::wstring system(MAX_PATH, L'\0');
    const UINT size = GetSystemDirectoryW(system.data(), static_cast<UINT>(system.size()));
    if (size == 0 || size >= system.size())
        throw std::runtime_error("failed to locate the Windows system directory");
    system.resize(size);
    return std::filesystem::path(system) / "tar.exe";
}

/// \brief why Windows refuses to delete `file` now, as it does a DLL a process has loaded;
///        none when it would delete it
/// \note It marks the file for deletion and clears the mark on the same handle, so the file stays.
std::optional<std::string> DeleteBlocker(const std::filesystem::path& file) {
    UniqueHandle handle(CreateFileW(file.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (!handle.valid()) return WindowsMessage(GetLastError());
    FILE_DISPOSITION_INFO disposition{TRUE};
    if (!SetFileInformationByHandle(handle.get(), FileDispositionInfo, &disposition, sizeof(disposition))) {
        return WindowsMessage(GetLastError());
    }
    disposition = FILE_DISPOSITION_INFO{FALSE};
    SetFileInformationByHandle(handle.get(), FileDispositionInfo, &disposition, sizeof(disposition));
    return std::nullopt;
}

bool IsDll(const std::filesystem::path& file) {
    return CompareStringOrdinal(file.extension().c_str(), -1, L".dll", -1, TRUE) == CSTR_EQUAL;
}

/// \brief `path` in the \\?\ form, which lifts MAX_PATH: flm is not long-path aware, and a runtime
///        moved into the quarantine has longer paths than it had
std::filesystem::path ExtendedLength(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    if (error) return path;
    const std::wstring text = absolute.lexically_normal().native();
    if (text.rfind(LR"(\\?\)", 0) == 0) return text;
    if (text.rfind(LR"(\\)", 0) == 0) return LR"(\\?\UNC\)" + text.substr(2);
    return LR"(\\?\)" + text;
}

std::uint64_t TreeSize(const std::filesystem::path& root) {
    std::uint64_t bytes = 0;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator it(ExtendedLength(root), error), end; !error && it != end;
         it.increment(error)) {
        std::error_code ignored;
        if (!it->is_regular_file(ignored)) continue;
        const std::uintmax_t size = it->file_size(ignored);
        if (!ignored) bytes += size;
    }
    return bytes;
}

/// \brief name the packages an uninstall leaves, which discovery still finds
void ReportKept(const PackageEnvironment& environment, const std::vector<std::filesystem::path>& unowned,
                const Hooks& hooks) {
    if (const std::filesystem::path root = environment(L"HIPEP_PKG_ROOT"); !root.empty()) {
        hooks.log("Left the package HIPEP_PKG_ROOT names in place: " + Text(root));
    }
    std::vector<std::filesystem::path> kept = unowned;
    if (const std::filesystem::path programs = environment(L"ProgramFiles"); !programs.empty()) {
        std::error_code error;
        for (std::filesystem::directory_iterator it(programs / kManagedFolder, error), end; !error && it != end;
             it.increment(error)) {
            std::error_code ignored;
            if (it->is_directory(ignored)) kept.push_back(it->path());
        }
    }
    for (const auto& folder : kept) hooks.log("Left " + Text(folder) + " in place: flm did not install it");
}

}  // namespace

void testing::ExtractHipEpArchiveWithTar(const std::filesystem::path& archive,
                                         const std::filesystem::path& staging_root) {
    constexpr DWORD kTarWaitMs = 10 * 60 * 1000;
    const std::filesystem::path tar = SystemTar();
    if (!Exists(tar)) throw std::runtime_error("Windows tar.exe not found at '" + Text(tar) + "'");
    UniqueHandle job(CreateJobObjectW(nullptr, nullptr));
    if (!job.valid()) throw std::runtime_error("failed to create a Windows job object for tar.exe");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &info, sizeof(info))) {
        throw std::runtime_error("failed to configure the tar.exe job object");
    }
    // Windows tar can lose non-ACP characters even when started with CreateProcessW.
    const auto archive_argument = ShortPath(archive).value_or(archive);
    const auto staging_argument = ShortPath(staging_root).value_or(staging_root);
    std::wstring command = QuoteForCreateProcess(tar.native()) + L" -xf " +
                           QuoteForCreateProcess(archive_argument.native()) + L" -C " +
                           QuoteForCreateProcess(staging_argument.native());
    command.push_back(L'\0');
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(tar.c_str(), command.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &startup, &process)) {
        throw std::runtime_error("failed to start tar.exe for '" + Text(archive) + "': " +
                                 WindowsMessage(GetLastError()));
    }
    UniqueHandle thread(process.hThread);
    UniqueHandle handle(process.hProcess);
    if (!AssignProcessToJobObject(job.get(), handle.get())) {
        TerminateProcess(handle.get(), 1);
        throw std::runtime_error("failed to assign tar.exe to its job object");
    }
    if (ResumeThread(thread.get()) == static_cast<DWORD>(-1)) {
        TerminateProcess(handle.get(), 1);
        throw std::runtime_error("failed to resume tar.exe");
    }
    const DWORD wait = WaitForSingleObject(handle.get(), kTarWaitMs);
    if (wait == WAIT_TIMEOUT) {
        TerminateProcess(handle.get(), 1);
        throw std::runtime_error("tar.exe timed out while extracting '" + Text(archive) + "'");
    }
    if (wait != WAIT_OBJECT_0) {
        throw std::runtime_error("failed while waiting for tar.exe on '" + Text(archive) + "'");
    }
    DWORD exit_code = 0;
    if (!GetExitCodeProcess(handle.get(), &exit_code)) {
        throw std::runtime_error("failed to read tar.exe exit code for '" + Text(archive) + "': " +
                                 WindowsMessage(GetLastError()));
    }
    if (exit_code != 0) {
        throw std::runtime_error("tar.exe failed to extract '" + Text(archive) + "' (exit " +
                                 std::to_string(exit_code) + ")");
    }
}

Package EnsureHipEpPackageForTest(const PackageEnvironment& environment, const HipEpInstallHooks& raw_hooks,
                                  std::optional<FileVersion> model_minimum) {
    Hooks hooks = ResolveHooks(raw_hooks);
    auto& preferred = hooks.release.minimum_ep_version;
    if (model_minimum && (!preferred || !AtLeast(*preferred, *model_minimum))) preferred = model_minimum;
    const PackageSearch search = SearchPackages(environment);
    // HIPEP_PKG_ROOT replaced AMDRT_PKG_ROOT, which is no longer read.
    if (const std::filesystem::path old_root = environment(L"AMDRT_PKG_ROOT");
        !old_root.empty() && environment(L"HIPEP_PKG_ROOT").empty()) {
        hooks.warn("AMDRT_PKG_ROOT ('" + Text(old_root) + "') is no longer read; set HIPEP_PKG_ROOT "
                   "to use that hip-ep package. Looking in the default locations instead.");
    }
    if (!search.candidates.empty() && search.candidates.front().source == "HIPEP_PKG_ROOT") {
        return FindPackage(search.candidates, search.notes, model_minimum);
    }
    if (auto package = FirstUsablePackage(search, hooks.release.minimum_ep_version,
                                          hooks.release.skipped_ep_versions)) {
        return *package;
    }
    try {
        const FileVersion fallback_minimum = model_minimum && AtLeast(*model_minimum, kLegacyHipEpVersion)
            ? *model_minimum : kLegacyHipEpVersion;
        return InstallManagedPackage(environment, hooks, fallback_minimum);
    } catch (const std::exception& install_error) {
        std::string message = install_error.what();
        try {
            FindPackage(search.candidates, search.notes, hooks.release.minimum_ep_version);
        } catch (const std::exception& discovery_error) {
            message += "\nDiscovery before auto-install failed with:\n";
            message += discovery_error.what();
        }
        throw std::runtime_error(message);
    }
}

std::string BuiltInHipEpVersion() {
    const HipEpRuntimeRelease& release = BuiltInRelease();
    return release.minimum_ep_version ? VersionText(*release.minimum_ep_version) : release.version;
}

Package EnsureHipEpPackage(const PackageEnvironment& environment, std::optional<FileVersion> model_minimum) {
    // Warn once per process about the obsolete environment variable.
    static std::atomic<bool> warned{false};
    HipEpInstallHooks hooks;
    hooks.warn = [](std::string_view text) {
        if (!warned.exchange(true)) header_print("WARNING", text);
    };
    Package package = EnsureHipEpPackageForTest(environment, hooks, model_minimum);
    // RegisterAmdGpuProvider passes OGA the library path as narrow text; a short path keeps it ASCII.
    package.bin = ShortPath(package.bin).value_or(package.bin);
    return package;
}

// On Windows, loaded DLLs already prevent deletion (checked by DeleteBlocker above), so the
// process-level usage lock is a no-op here.
HipEpUsageLock::~HipEpUsageLock() = default;

void HipEpUsageLock::reset() noexcept { fd_ = -1; }

HipEpUsageLock AcquireHipEpUsageLock(const std::filesystem::path&) { return {}; }

bool UninstallHipEpPackage(const PackageEnvironment& environment, const HipEpInstallHooks& raw_hooks) {
    const Hooks hooks = ResolveHooks(raw_hooks);
    if (environment(kLocalAppDataVariable).empty()) {
        throw std::runtime_error("%LOCALAPPDATA% is not set, so flm cannot find the hip-ep it installed");
    }
    const ManagedPaths paths = BuildPaths(environment, hooks.release);
    EnsureNotReparseIfExists(paths.package_root, "managed hip-ep root");
    EnsureNotReparseIfExists(paths.installer_root, "installer root");
    EnsureNotReparseIfExists(paths.cache_root, "installer cache root");
    EnsureNotReparseIfExists(paths.lock_root, "installer lock root");
    EnsureNotReparseIfExists(paths.staging_root, "installer staging root");
    EnsureNotReparseIfExists(paths.quarantine_root, "installer quarantine root");

    std::vector<std::pair<std::string, std::filesystem::path>> runtimes;
    std::vector<std::filesystem::path> unowned;
    std::error_code error;
    for (std::filesystem::directory_iterator it(paths.package_root, error), end; !error && it != end;
         it.increment(error)) {
        if (!it->is_directory(error)) continue;
        std::optional<std::string> version;
        if (!IsReparsePoint(it->path())) version = ManagedVersion(it->path());
        if (version) {
            runtimes.emplace_back(std::move(*version), it->path());
        } else {
            unowned.push_back(it->path());
        }
    }
    const bool had_installer_files = Exists(paths.installer_root);
    if (runtimes.empty() && !had_installer_files) {
        hooks.log("No hip-ep that flm installed is under " + Text(paths.package_root));
        ReportKept(environment, unowned, hooks);
        return true;
    }

    // An install holds the lock of its version until it is done, and leaves no lock file behind.
    std::set<std::string> versions{hooks.release.version};
    for (const auto& runtime : runtimes) versions.insert(runtime.first);
    for (std::filesystem::directory_iterator it(paths.lock_root, error), end; !error && it != end;
         it.increment(error)) {
        if (it->path().extension() == ".lock") versions.insert(Text(it->path().stem()));
    }
    EnsureDirectories(paths.lock_root, "installer lock");
    std::vector<UniqueHandle> locks;
    for (const std::string& version : versions) {
        locks.push_back(TryLock(paths.lock_root / (version + ".lock")));
        if (!locks.back().valid()) {
            hooks.log("Another flm process is installing hip-ep " + version +
                      ", so nothing was removed. Run `flm uninstall hipep` again when it is done");
            return false;
        }
    }

    // A process keeps the package's DLLs loaded until it exits; deleting the rest of its files
    // would break that process later, so a runtime in use stays whole.
    for (const auto& [version, root] : runtimes) {
        for (const auto& entry : std::filesystem::directory_iterator(DllFolder(root))) {
            if (!entry.is_regular_file() || !IsDll(entry.path())) continue;
            if (const auto blocker = DeleteBlocker(entry.path())) {
                hooks.log("hip-ep " + version + " is in use, so nothing was removed: Windows cannot delete " +
                          Text(entry.path()) + " (" + *blocker +
                          "), as when a running flm has loaded it for an oga-hipep model. Stop that process "
                          "and run `flm uninstall hipep` again");
                return false;
            }
        }
    }

    bool clean = true;
    const std::uint64_t installer_bytes = TreeSize(paths.installer_root);
    for (const auto& [version, root] : runtimes) {
        const std::uint64_t bytes = TreeSize(root);
        // One rename takes the whole runtime out of discovery, before any file of it is deleted.
        EnsureDirectories(paths.quarantine_root, "installer quarantine");
        std::filesystem::rename(root, UniqueChild(paths.quarantine_root, "uninstall-" + version), error);
        if (error) {
            hooks.log("Failed to remove hip-ep " + version + ": cannot move " + Text(root) + ": " + error.message());
            clean = false;
            continue;
        }
        hooks.log("Removed hip-ep " + version + " (" + BytesText(bytes) + ") from " + Text(root));
    }
    bool installer_clean = true;
    for (const auto& folder : {paths.cache_root, paths.staging_root, paths.quarantine_root}) {
        std::filesystem::remove_all(ExtendedLength(folder), error);
        if (error) {
            hooks.log("Failed to delete all of " + Text(folder) + " (" + error.message() +
                      "). Run `flm uninstall hipep` again");
            installer_clean = false;
        }
    }
    if (had_installer_files && installer_clean) {
        hooks.log("Removed the installer's files (" + BytesText(installer_bytes) + ") from " +
                  Text(paths.installer_root));
    }
    locks.clear();
    for (const auto& folder : {paths.lock_root, paths.installer_root, paths.package_root}) {
        std::filesystem::remove(folder, error);
    }
    ReportKept(environment, unowned, hooks);
    if (!clean || !installer_clean) return false;
    hooks.log("Models stay installed; `flm remove <model_tag>` removes one. Loading an oga-hipep model installs "
              "hip-ep again when flm finds no other package");
    return true;
}

}  // namespace flm::oga

#endif  // _WIN32
