// Copyright (c) 2026 Advanced Micro Devices, Inc.

/// \file oga_runtime_install.hpp
/// \brief Private helpers that find or install the fixed hip-ep runtime for oga-hipep
#pragma once

#include "oga/oga_api.hpp"
#include "download_model.hpp"

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace flm::oga {

/// \brief the fixed hip-ep archive this build auto-installs
struct HipEpRuntimeRelease {
    std::string version;
    std::string archive_name;
    std::string url;
    std::uint64_t archive_size = 0;
    std::uint64_t expanded_size = 0;
    std::string sha256;
    /// \brief minimum hipgpu.dll version for packages selected by automatic discovery
    std::optional<FileVersion> minimum_ep_version;
    /// \brief minimum glibc (major.minor) for a Linux auto-install of this archive. Unset skips the
    ///        check. Windows does not read it. HIPEP_PKG_ROOT and a package already on disk skip it too.
    std::optional<std::string> minimum_glibc;
    /// \brief hipgpu.dll versions that automatic discovery passes over while another package
    ///        qualifies, unless a model's minimum asks for that version or later. Only Windows
    ///        reads it. A download that fails falls back to one only when no other installed package
    ///        qualifies; HIPEP_PKG_ROOT is not checked.
    std::vector<FileVersion> skipped_ep_versions;
};

/// \brief test-only overrides for the private installer
struct HipEpInstallHooks {
    std::optional<HipEpRuntimeRelease> release;
    std::function<bool(const download_utils::DownloadRequest&, std::function<void(double)>)> download;
    std::function<void(const std::filesystem::path&, const std::filesystem::path&)> extract_archive;
    std::function<std::optional<std::filesystem::path>(const std::filesystem::path&)> download_path;
    std::function<std::filesystem::space_info(const std::filesystem::path&)> space;
    std::function<void(std::string_view)> log;
    std::function<void(std::string_view)> warn;
    /// \brief replaces gnu_get_libc_version() for the Linux auto-install check
    std::function<std::string()> glibc_version;
    // Allow the shared downloader's 60-minute timeout plus extraction to complete.
    std::chrono::milliseconds lock_wait = std::chrono::minutes(75);
    std::chrono::milliseconds lock_poll = std::chrono::milliseconds(250);
};

/// \brief the hip-ep version of the fixed release, as a model's min_version is compared with it
/// \note On Windows that is the file version of the release's EP library, which is what the
///       load compares (InspectPackage), not the release's name. A Linux package states none,
///       so there it is the release's name.
std::string BuiltInHipEpVersion();

/// \brief find a usable hip-ep package, or auto-install the fixed per-user runtime
Package EnsureHipEpPackage(const PackageEnvironment& environment,
                           std::optional<FileVersion> model_minimum = {});

/// \brief test hook for the private installer
Package EnsureHipEpPackageForTest(const PackageEnvironment& environment,
                                  const HipEpInstallHooks& hooks,
                                  std::optional<FileVersion> model_minimum = {});

#ifndef _WIN32
/// \brief test-only overrides for AcquireHipEpUsageLock on Linux
struct HipEpUsageLockHooks {
    /// \brief replaces open(marker, O_RDONLY | O_CLOEXEC | O_NOFOLLOW); returns fd >= 0 or -1 with errno set
    std::function<int(const std::filesystem::path&)> open_marker;
    /// \brief replaces flock(fd, operation); returns 0 or -1 with errno set
    std::function<int(int, int)> flock_file;
    /// \brief receives best-effort fallback warnings (defaults to header_print("WARNING", ...))
    std::function<void(std::string_view)> warn;
};
#endif

/// \brief holds a shared lock on a loaded managed hip-ep package so uninstall refuses to remove it
///        while this process uses it (POSIX flock on Linux; no-op on Windows)
class HipEpUsageLock {
public:
    HipEpUsageLock() = default;
    ~HipEpUsageLock();
    HipEpUsageLock(const HipEpUsageLock&) = delete;
    HipEpUsageLock& operator=(const HipEpUsageLock&) = delete;
    HipEpUsageLock(HipEpUsageLock&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    HipEpUsageLock& operator=(HipEpUsageLock&& other) noexcept {
        if (this != &other) {
            reset();
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }

    bool held() const noexcept { return fd_ >= 0; }
    void reset() noexcept;

private:
    friend HipEpUsageLock AcquireHipEpUsageLock(const std::filesystem::path& package_bin);
#ifndef _WIN32
    friend HipEpUsageLock AcquireHipEpUsageLockForTest(const std::filesystem::path& package_bin,
                                                        const HipEpUsageLockHooks& hooks);
#endif
    explicit HipEpUsageLock(int fd) noexcept : fd_(fd) {}
    int fd_ = -1;
};

/// \brief acquire a shared usage lock on the managed hip-ep package owning `package_bin`
/// \note Returns an empty lock for unmanaged packages (such as HIPEP_PKG_ROOT or manually unzipped
///       folders), on Windows (where loaded DLLs already block deletion), and on Linux when the
///       marker cannot be opened (other than ENOENT) or flock is unsupported/unavailable
///       (ENOLCK/EOPNOTSUPP/ENOSYS/EINVAL), after logging a warning.
/// \throws std::runtime_error if a managed package is being uninstalled or was removed while loading
HipEpUsageLock AcquireHipEpUsageLock(const std::filesystem::path& package_bin);

#ifndef _WIN32
/// \brief test hook for AcquireHipEpUsageLock on Linux
HipEpUsageLock AcquireHipEpUsageLockForTest(const std::filesystem::path& package_bin,
                                            const HipEpUsageLockHooks& hooks);
#endif

/// \brief remove what EnsureHipEpPackage installed: each %LOCALAPPDATA%\hip-ep\flm-<version>
///        (Windows) or $XDG_DATA_HOME/hip-ep/flm-<version> (Linux) its marker claims, and the
///        installer's files
/// \note Every other package stays. So does everything, when a runtime is in use or being
///       installed. Of the hooks, only `release` (whose lock it also takes) and `log` are read.
/// \return whether nothing flm installed is left
/// \throws std::runtime_error when the per-user data root is unset or one of the roots is a link
bool UninstallHipEpPackage(const PackageEnvironment& environment, const HipEpInstallHooks& hooks = {});

namespace testing {

/// \brief the CreateProcessW tar extractor the installer uses in production
void ExtractHipEpArchiveWithTar(const std::filesystem::path& archive,
                                const std::filesystem::path& staging_root);

}  // namespace testing

}  // namespace flm::oga
