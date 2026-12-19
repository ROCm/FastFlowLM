// Copyright (c) 2026 Advanced Micro Devices, Inc.

// Linux hip-ep installer: usage lock and uninstall. The OGA libraries are empty files and the download is a
// stub, so no GPU, no hip-ep package and no network are needed.

#include "oga/oga_api.hpp"
#include "../../common/oga/oga_runtime_install.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The installer's own sources are linked, and with them the downloader's two entry points they name. The
// tests give the installer a download hook, so these are never called.
namespace download_utils {
std::string calculate_file_sha256(const std::string&) { return "test-sha256"; }
bool download_file_atomic(const DownloadRequest&, std::function<void(double)>) { return false; }
}  // namespace download_utils

namespace {

namespace fs = std::filesystem;

int g_failures = 0;

#define REQUIRE(condition)                                                                       \
    do {                                                                                         \
        if (!(condition)) {                                                                      \
            std::cerr << "  FAILED " << __FILE__ << ":" << __LINE__ << ": " #condition << "\n";  \
            ++g_failures;                                                                        \
            return;                                                                              \
        }                                                                                        \
    } while (false)

template <typename Exception, typename Function>
std::string Throws(Function&& function) {
    try {
        function();
    } catch (const Exception& error) {
        return error.what();
    }
    return {};
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void Touch(const fs::path& path, const std::string& text = {}) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

/// \brief an XDG_DATA_HOME of its own, and the hooks that install a fake hip-ep 9.9.9 into it
struct Fixture {
    fs::path root;
    std::vector<std::string> log;
    flm::oga::HipEpRuntimeRelease release{
        "9.9.9", "hipep-test.zip", "https://example.invalid/hipep-test.zip", 16, 64, "test-sha256", std::nullopt,
        std::nullopt, {}};

    Fixture() {
        char pattern[] = "/tmp/flm-hipep-linux-XXXXXX";
        const char* made = ::mkdtemp(pattern);
        if (!made) throw std::runtime_error("mkdtemp failed");
        root = made;
    }
    ~Fixture() {
        std::error_code error;
        fs::remove_all(root, error);
    }

    flm::oga::PackageEnvironment environment() const {
        const fs::path data = root;
        return [data](const wchar_t* name) -> fs::path {
            return std::wstring_view(name) == L"XDG_DATA_HOME" ? data : fs::path{};
        };
    }

    flm::oga::HipEpInstallHooks hooks() {
        flm::oga::HipEpInstallHooks hooks;
        hooks.release = release;
        hooks.download = [](const download_utils::DownloadRequest& request, std::function<void(double)>) {
            Touch(request.destination, "0123456789abcdef");
            return true;
        };
        hooks.extract_archive = [](const fs::path&, const fs::path& staging) { MakePackage(staging); };
        hooks.space = [](const fs::path&) {
            return fs::space_info{1ULL << 30, 1ULL << 30, 1ULL << 30};
        };
        hooks.log = [this](std::string_view text) { log.emplace_back(text); };
        hooks.warn = [](std::string_view) {};
        hooks.lock_wait = std::chrono::seconds(5);
        hooks.lock_poll = std::chrono::milliseconds(10);
        return hooks;
    }

    static void MakePackage(const fs::path& root) {
        for (const char* file : {"libonnxruntime-genai.so", "libonnxruntime.so.1", flm::oga::kAmdGpuProviderLibrary})
            Touch(root / "lib" / file);
    }

    flm::oga::Package Install() { return flm::oga::EnsureHipEpPackageForTest(environment(), hooks()); }
    bool Uninstall() { return flm::oga::UninstallHipEpPackage(environment(), hooks()); }
    std::string Log() const {
        std::string all;
        for (const std::string& line : log) all += line + "\n";
        return all;
    }
    fs::path managed() const { return root / "hip-ep" / "flm-9.9.9"; }
    fs::path marker() const { return managed() / ".flm-hipep-install.json"; }

    /// \brief the lock files the installer keeps in hip-ep-install
    std::vector<std::string> LockFiles() const {
        std::vector<std::string> names;
        std::error_code error;
        for (fs::directory_iterator it(root / "hip-ep-install", error), end; !error && it != end; it.increment(error)) {
            const std::string name = it->path().filename().string();
            if (name.rfind("lock-", 0) == 0) names.push_back(name);
        }
        return names;
    }
};

/// \brief a child that loads the runtime as flm does: it takes the usage lock, then waits to be killed
pid_t SpawnUser(const fs::path& bin) {
    int ready[2];
    if (::pipe(ready) != 0) throw std::runtime_error("pipe failed");
    const pid_t child = ::fork();
    if (child < 0) throw std::runtime_error("fork failed");
    if (child == 0) {
        ::close(ready[0]);
        flm::oga::HipEpUsageLock lock;
        try {
            lock = flm::oga::AcquireHipEpUsageLock(bin);
        } catch (...) {
            ::_exit(2);
        }
        const char byte = lock.held() ? 'k' : 'n';
        if (::write(ready[1], &byte, 1) != 1) ::_exit(3);
        ::close(ready[1]);
        for (;;) ::pause();
    }
    ::close(ready[1]);
    char byte = 0;
    const ssize_t got = ::read(ready[0], &byte, 1);
    ::close(ready[0]);
    if (got != 1 || byte != 'k') {
        ::kill(child, SIGKILL);
        ::waitpid(child, nullptr, 0);
        throw std::runtime_error("the child did not take the usage lock");
    }
    return child;
}

void KillAndReap(pid_t child, int signal_number) {
    ::kill(child, signal_number);
    ::waitpid(child, nullptr, 0);
}

void TestInstallsAFolderTheLockCanFind() {
    Fixture fixture;
    const auto package = fixture.Install();
    REQUIRE(package.bin == fixture.managed() / "lib");
    REQUIRE(fs::is_regular_file(fixture.marker()));
    const auto lock = flm::oga::AcquireHipEpUsageLock(package.bin);
    REQUIRE(lock.held());
}

void TestUninstallRefusesWhileAProcessHoldsTheUsageLock() {
    Fixture fixture;
    const auto package = fixture.Install();
    flm::oga::HipEpUsageLock lock = flm::oga::AcquireHipEpUsageLock(package.bin);
    REQUIRE(lock.held());

    REQUIRE(!fixture.Uninstall());
    REQUIRE(Contains(fixture.Log(), "hip-ep 9.9.9 is in use by a running flm process, so nothing was removed"));
    REQUIRE(fs::is_regular_file(fixture.marker()));
    REQUIRE(fs::is_regular_file(package.bin / "libonnxruntime-genai.so"));
    // A refused uninstall leaves nothing of its own behind.
    REQUIRE(fixture.LockFiles().empty());

    lock.reset();
    REQUIRE(!lock.held());
    REQUIRE(fixture.Uninstall());
    REQUIRE(!fs::exists(fixture.root / "hip-ep"));
    REQUIRE(!fs::exists(fixture.root / "hip-ep-install"));
}

void TestTheLockIsReleasedWhenTheProcessDies() {
    for (const int signal_number : {SIGKILL, SIGTERM}) {
        Fixture fixture;
        const auto package = fixture.Install();
        const pid_t user = SpawnUser(package.bin);

        REQUIRE(!fixture.Uninstall());
        REQUIRE(fs::is_regular_file(fixture.marker()));

        KillAndReap(user, signal_number);
        REQUIRE(fixture.Uninstall());
        REQUIRE(!fs::exists(fixture.root / "hip-ep"));
    }
}

void TestLoadingWhileUninstallHoldsTheExclusiveLockFails() {
    Fixture fixture;
    const auto package = fixture.Install();
    const int fd = ::open(fixture.marker().c_str(), O_RDWR | O_CLOEXEC);
    REQUIRE(fd >= 0);
    REQUIRE(::flock(fd, LOCK_EX | LOCK_NB) == 0);

    const std::string text =
        Throws<std::runtime_error>([&] { (void)flm::oga::AcquireHipEpUsageLock(package.bin); });
    REQUIRE(Contains(text, "is being uninstalled"));

    ::close(fd);
    REQUIRE(flm::oga::AcquireHipEpUsageLock(package.bin).held());
}

void TestAPackageFlmDidNotInstallGetsNoLockAndStays() {
    Fixture fixture;
    const fs::path manual = fixture.root / "hip-ep" / "hip-ep-0.5.5";
    Fixture::MakePackage(manual);

    REQUIRE(!flm::oga::AcquireHipEpUsageLock(manual / "lib").held());
    REQUIRE(fixture.Uninstall());
    REQUIRE(fs::is_regular_file(manual / "lib" / "libonnxruntime-genai.so"));
    REQUIRE(Contains(fixture.Log(), "flm did not install it"));
}

void TestUninstallRefusesWhileAnotherProcessInstallsOrUninstalls() {
    Fixture fixture;
    fixture.Install();
    const fs::path lock_file = fixture.root / "hip-ep-install" / "lock-9.9.9";
    const int fd = ::open(lock_file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    REQUIRE(fd >= 0);
    REQUIRE(::flock(fd, LOCK_EX | LOCK_NB) == 0);

    REQUIRE(!fixture.Uninstall());
    REQUIRE(Contains(fixture.Log(), "Another flm process is installing or uninstalling hip-ep 9.9.9"));
    REQUIRE(fs::is_regular_file(fixture.marker()));

    ::close(fd);
    REQUIRE(fixture.Uninstall());
}

void TestConcurrentUninstallsRemoveEverythingOnce() {
    for (int round = 0; round < 20; ++round) {
        Fixture fixture;
        fixture.Install();
        std::vector<pid_t> children;
        for (int index = 0; index < 4; ++index) {
            const pid_t child = ::fork();
            REQUIRE(child >= 0);
            if (child == 0) {
                try {
                    auto hooks = fixture.hooks();
                    hooks.log = [](std::string_view) {};
                    ::_exit(flm::oga::UninstallHipEpPackage(fixture.environment(), hooks) ? 0 : 1);
                } catch (const std::exception& error) {
                    std::cerr << "  child exception: " << error.what() << "\n";
                    ::_exit(2);
                } catch (...) {
                    ::_exit(2);
                }
            }
            children.push_back(child);
        }
        int removed_or_found_nothing = 0;
        for (const pid_t child : children) {
            int status = 0;
            ::waitpid(child, &status, 0);
            REQUIRE(WIFEXITED(status));
            REQUIRE(WEXITSTATUS(status) != 2);
            if (WEXITSTATUS(status) == 0) ++removed_or_found_nothing;
        }
        REQUIRE(removed_or_found_nothing >= 1);
        REQUIRE(!fs::exists(fixture.root / "hip-ep"));
        REQUIRE(!fs::exists(fixture.root / "hip-ep-install"));
        REQUIRE(fixture.LockFiles().empty());
    }
}

void TestInstallRecoversWhenUninstallRemovesInstallerDir() {
    Fixture fixture;
    fixture.Install();
    const fs::path installer_root = fixture.root / "hip-ep-install";
    const fs::path lock_file = installer_root / "lock-9.9.9";
    const int fd = ::open(lock_file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    REQUIRE(fd >= 0);
    REQUIRE(::flock(fd, LOCK_EX | LOCK_NB) == 0);
    // Simulate an uninstall that removed the package and is about to remove hip-ep-install.
    fs::remove_all(fixture.root / "hip-ep");

    int waiting_pipe[2];
    if (::pipe(waiting_pipe) != 0) {
        ::close(fd);
        REQUIRE(false);
    }
    const pid_t child = ::fork();
    if (child < 0) {
        ::close(fd);
        ::close(waiting_pipe[0]);
        ::close(waiting_pipe[1]);
        REQUIRE(false);
    }
    if (child == 0) {
        ::close(fd);
        ::close(waiting_pipe[0]);
        try {
            auto hooks = fixture.hooks();
            hooks.lock_poll = std::chrono::milliseconds(20);
            hooks.log = [&](std::string_view text) {
                if (waiting_pipe[1] >= 0 && text.find("Waiting for another FLM process") != std::string_view::npos) {
                    const char byte = 'w';
                    if (::write(waiting_pipe[1], &byte, 1) != 1) ::_exit(3);
                    ::close(waiting_pipe[1]);
                    waiting_pipe[1] = -1;
                }
            };
            const auto package = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks);
            ::_exit(fs::is_regular_file(package.bin / "libonnxruntime-genai.so") ? 0 : 4);
        } catch (const std::exception& error) {
            std::cerr << "  child exception: " << error.what() << "\n";
            ::_exit(2);
        } catch (...) {
            ::_exit(2);
        }
    }
    ::close(waiting_pipe[1]);
    char byte = 0;
    const ssize_t got = ::read(waiting_pipe[0], &byte, 1);
    ::close(waiting_pipe[0]);

    // Finish uninstall cleanup while the installer child is polling TryLock(): remove cache,
    // staging, lock file, and the entire hip-ep-install directory.
    std::error_code remove_error;
    fs::remove_all(installer_root / "cache", remove_error);
    fs::remove_all(installer_root / "staging", remove_error);
    fs::remove(lock_file, remove_error);
    ::close(fd);
    fs::remove(installer_root, remove_error);

    int status = 0;
    ::waitpid(child, &status, 0);
    REQUIRE(got == 1 && byte == 'w');
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
    REQUIRE(fs::is_regular_file(fixture.managed() / "lib" / "libonnxruntime-genai.so"));
    REQUIRE(flm::oga::AcquireHipEpUsageLock(fixture.managed() / "lib").held());
}

void TestInstallAfterUninstallWorks() {
    Fixture fixture;
    fixture.Install();
    REQUIRE(fixture.Uninstall());
    const auto package = fixture.Install();
    REQUIRE(fs::is_regular_file(package.bin / "libonnxruntime-genai.so"));
    REQUIRE(flm::oga::AcquireHipEpUsageLock(package.bin).held());
}

void TestUsageLockFallsBackWhenFlockIsUnsupported() {
    Fixture fixture;
    const auto package = fixture.Install();
    const std::vector<int> best_effort_errors = {
        ENOLCK,
        EOPNOTSUPP,
#if defined(ENOTSUP) && ENOTSUP != EOPNOTSUPP
        ENOTSUP,
#endif
        ENOSYS,
        EINVAL,
    };
    for (const int err : best_effort_errors) {
        int opened_fd = -1;
        int seen_op = 0;
        std::vector<std::string> warnings;
        flm::oga::HipEpUsageLockHooks hooks;
        hooks.flock_file = [&](int fd, int op) {
            opened_fd = fd;
            seen_op = op;
            errno = err;
            return -1;
        };
        hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

        const auto lock = flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks);
        REQUIRE(!lock.held());
        REQUIRE(opened_fd >= 0);
        REQUIRE(seen_op == (LOCK_SH | LOCK_NB));
        REQUIRE(::fcntl(opened_fd, F_GETFD) == -1 && errno == EBADF);
        REQUIRE(warnings.size() == 1);
        REQUIRE(Contains(warnings.front(), "could not lock hip-ep usage lock"));
        REQUIRE(Contains(warnings.front(), std::strerror(err)));
        REQUIRE(Contains(warnings.front(), "continuing without usage lock"));
    }

    // EINTR is retried and succeeds without warning.
    {
        int calls = 0;
        std::vector<std::string> warnings;
        flm::oga::HipEpUsageLockHooks hooks;
        hooks.flock_file = [&](int fd, int op) {
            if (++calls == 1) {
                errno = EINTR;
                return -1;
            }
            return ::flock(fd, op);
        };
        hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

        const auto lock = flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks);
        REQUIRE(lock.held());
        REQUIRE(calls == 2);
        REQUIRE(warnings.empty());
    }

    // EWOULDBLOCK / EAGAIN still reject loading while uninstall holds the lock.
    for (const int err : {EWOULDBLOCK, EAGAIN}) {
        int opened_fd = -1;
        std::vector<std::string> warnings;
        flm::oga::HipEpUsageLockHooks hooks;
        hooks.flock_file = [&](int fd, int) {
            opened_fd = fd;
            errno = err;
            return -1;
        };
        hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

        const std::string text = Throws<std::runtime_error>(
            [&] { (void)flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks); });
        REQUIRE(Contains(text, "is being uninstalled"));
        REQUIRE(opened_fd >= 0);
        REQUIRE(::fcntl(opened_fd, F_GETFD) == -1 && errno == EBADF);
        REQUIRE(warnings.empty());
    }

    // Unexpected flock errors outside the best-effort set still fail loudly.
    {
        int opened_fd = -1;
        std::vector<std::string> warnings;
        flm::oga::HipEpUsageLockHooks hooks;
        hooks.flock_file = [&](int fd, int) {
            opened_fd = fd;
            errno = EIO;
            return -1;
        };
        hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

        const std::string text = Throws<std::runtime_error>(
            [&] { (void)flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks); });
        REQUIRE(Contains(text, "failed to lock hip-ep usage lock"));
        REQUIRE(opened_fd >= 0);
        REQUIRE(::fcntl(opened_fd, F_GETFD) == -1 && errno == EBADF);
        REQUIRE(warnings.empty());
    }
}

void TestUsageLockFallsBackOnNonEnoentOpenErrors() {
    Fixture fixture;
    const auto package = fixture.Install();

    for (const int err : {EACCES, EROFS, EMFILE}) {
        std::vector<std::string> warnings;
        flm::oga::HipEpUsageLockHooks hooks;
        hooks.open_marker = [&](const fs::path&) {
            errno = err;
            return -1;
        };
        hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

        const auto lock = flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks);
        REQUIRE(!lock.held());
        REQUIRE(warnings.size() == 1);
        REQUIRE(Contains(warnings.front(), "could not open hip-ep usage lock"));
        REQUIRE(Contains(warnings.front(), std::strerror(err)));
        REQUIRE(Contains(warnings.front(), "continuing without usage lock"));
    }

    // ENOENT means the package disappeared while loading and must still fail.
    {
        std::vector<std::string> warnings;
        flm::oga::HipEpUsageLockHooks hooks;
        hooks.open_marker = [&](const fs::path&) {
            errno = ENOENT;
            return -1;
        };
        hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

        const std::string text = Throws<std::runtime_error>(
            [&] { (void)flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks); });
        REQUIRE(Contains(text, "was removed while loading"));
        REQUIRE(warnings.empty());
    }

    // Real O_NOFOLLOW open() failure (ELOOP) warns and continues unlocked on load, while uninstall still fails loudly.
    {
        const fs::path target = fixture.root / "marker-target.json";
        fs::rename(fixture.marker(), target);
        fs::create_symlink(target, fixture.marker());

        std::vector<std::string> warnings;
        flm::oga::HipEpUsageLockHooks hooks;
        hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

        const auto lock = flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks);
        REQUIRE(!lock.held());
        REQUIRE(warnings.size() == 1);
        REQUIRE(Contains(warnings.front(), "could not open hip-ep usage lock"));
        REQUIRE(Contains(warnings.front(), "continuing without usage lock"));
        REQUIRE(!flm::oga::AcquireHipEpUsageLock(package.bin).held());

        const std::string uninstall_error = Throws<std::runtime_error>([&] { (void)fixture.Uninstall(); });
        REQUIRE(Contains(uninstall_error, "failed to open hip-ep usage lock"));
    }
}

/// \brief a download hook that records whether the auto-install tried to fetch the archive
flm::oga::HipEpInstallHooks HooksRequiring(Fixture& fixture, const char* host, const char* required,
                                           bool* downloaded) {
    flm::oga::HipEpInstallHooks hooks = fixture.hooks();
    hooks.release->minimum_glibc = required;
    hooks.glibc_version = [host] { return std::string(host); };
    hooks.download = [downloaded](const download_utils::DownloadRequest& request, std::function<void(double)>) {
        *downloaded = true;
        Touch(request.destination, "0123456789abcdef");
        return true;
    };
    return hooks;
}

void TestGlibcTooOldDoesNotDownload() {
    const char* hosts[] = {"2.39", "2.41", "2.42", "2.4", "", "abc", "2"};
    for (const char* host : hosts) {
        Fixture fixture;
        bool downloaded = false;
        const std::string text = Throws<std::runtime_error>([&] {
            (void)flm::oga::EnsureHipEpPackageForTest(fixture.environment(),
                                                      HooksRequiring(fixture, host, "2.43", &downloaded));
        });
        REQUIRE(Contains(text, "needs glibc 2.43"));
        REQUIRE(Contains(text, std::string("reports glibc '") + host + "'"));
        REQUIRE(Contains(text, "The download was not started"));
        REQUIRE(Contains(text, "HIPEP_PKG_ROOT"));
        REQUIRE(Contains(text, "supports Ubuntu 26.04 or later"));
        REQUIRE(Contains(text, "built for this host"));
        REQUIRE(Contains(text, "Ubuntu 24.04, Ubuntu 25.10 or Debian 13"));
        // The archive is what does not load here, so the generic "unzip it yourself" advice must not appear.
        REQUIRE(!Contains(text, "yourself"));
        REQUIRE(!downloaded);
        REQUIRE(!fs::exists(fixture.managed()));
    }
}

void TestGlibcNewEnoughInstalls() {
    const char* hosts[] = {"2.43", "2.44", "3.0", "2.43.1", "2.43-0ubuntu2.8"};
    for (const char* host : hosts) {
        Fixture fixture;
        bool downloaded = false;
        const auto package = flm::oga::EnsureHipEpPackageForTest(
            fixture.environment(), HooksRequiring(fixture, host, "2.43", &downloaded));
        REQUIRE(package.bin == fixture.managed() / "lib");
        REQUIRE(downloaded);
    }
    // Numeric, not textual: 2.39 is newer than 2.4.
    Fixture fixture;
    bool downloaded = false;
    const auto package = flm::oga::EnsureHipEpPackageForTest(
        fixture.environment(), HooksRequiring(fixture, "2.39", "2.4", &downloaded));
    REQUIRE(package.bin == fixture.managed() / "lib");
    REQUIRE(downloaded);
}

/// \brief the "unzip it yourself" advice stays for failures that unzipping can fix, such as a failed download
void TestOtherInstallFailuresKeepTheUnzipAdvice() {
    Fixture fixture;
    auto hooks = HooksRequiring(fixture, "2.43", "2.43", nullptr);
    hooks.download = [](const download_utils::DownloadRequest&, std::function<void(double)>) { return false; };
    const std::string text = Throws<std::runtime_error>(
        [&] { (void)flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    REQUIRE(Contains(text, "failed to download hip-ep"));
    REQUIRE(Contains(text, "Or unzip hipep-test.zip yourself and set HIPEP_PKG_ROOT to its root."));
    REQUIRE(!Contains(text, "supports Ubuntu 26.04"));
}

/// \brief the glibc minimum of the built-in release parses. A typo such as "2,43" would refuse every host, and
///        no other case reads the built-in release (they all pass their own). No download is reached: the stub
///        host has too little free space for the real archive.
void TestBuiltInMinimumGlibcParses() {
    {
        Fixture fixture;
        auto hooks = fixture.hooks();
        hooks.release.reset();  // the built-in release
        hooks.glibc_version = [] { return std::string("99.0"); };
        const std::string text = Throws<std::runtime_error>(
            [&] { (void)flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
        REQUIRE(!text.empty());  // it got past the glibc check and failed for another reason
        REQUIRE(!Contains(text, "needs glibc"));
    }
    {
        Fixture fixture;
        auto hooks = fixture.hooks();
        hooks.release.reset();
        hooks.glibc_version = [] { return std::string("0.0"); };
        const std::string text = Throws<std::runtime_error>(
            [&] { (void)flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
        REQUIRE(Contains(text, "needs glibc"));
    }
}

void TestInstalledPackageSkipsTheGlibcCheck() {
    Fixture fixture;
    const auto first = fixture.Install();
    bool downloaded = false;
    const auto again = flm::oga::EnsureHipEpPackageForTest(
        fixture.environment(), HooksRequiring(fixture, "2.39", "2.43", &downloaded));
    REQUIRE(again.bin == first.bin);
    REQUIRE(!downloaded);
}

void TestHipepPkgRootSkipsTheGlibcCheck() {
    Fixture fixture;
    const fs::path named = fixture.root / "named";
    Fixture::MakePackage(named);
    bool downloaded = false;
    const fs::path data = fixture.root;
    flm::oga::PackageEnvironment environment = [data, named](const wchar_t* key) -> fs::path {
        const std::wstring_view name(key);
        if (name == L"XDG_DATA_HOME") return data;
        if (name == L"HIPEP_PKG_ROOT") return named;
        return {};
    };
    const auto package = flm::oga::EnsureHipEpPackageForTest(
        environment, HooksRequiring(fixture, "2.39", "2.43", &downloaded));
    REQUIRE(package.bin == named / "lib");
    REQUIRE(package.source == "HIPEP_PKG_ROOT");
    REQUIRE(!downloaded);
}

void TestRealHostGlibc() {
    Fixture allow;
    bool allow_downloaded = false;
    auto allow_hooks = HooksRequiring(allow, "unused", "0.0", &allow_downloaded);
    allow_hooks.glibc_version = {};
    const auto package = flm::oga::EnsureHipEpPackageForTest(allow.environment(), allow_hooks);
    REQUIRE(package.bin == allow.managed() / "lib");
    REQUIRE(allow_downloaded);

    Fixture refuse;
    bool refuse_downloaded = false;
    auto refuse_hooks = HooksRequiring(refuse, "unused", "99.0", &refuse_downloaded);
    refuse_hooks.glibc_version = {};
    const std::string text = Throws<std::runtime_error>([&] {
        (void)flm::oga::EnsureHipEpPackageForTest(refuse.environment(), refuse_hooks);
    });
    REQUIRE(Contains(text, "needs glibc 99.0"));
    REQUIRE(Contains(text, "reports glibc '"));
    REQUIRE(Contains(text, "The download was not started"));
    REQUIRE(Contains(text, "supports Ubuntu 26.04 or later"));
    REQUIRE(Contains(text, "built for this host"));
    REQUIRE(!Contains(text, "yourself"));
    REQUIRE(!refuse_downloaded);
    REQUIRE(!fs::exists(refuse.managed()));
    std::cout << "  host glibc check refused with: " << text << "\n";
}

void TestUsageLockThrowsWhenRemovedAfterFlock() {
    Fixture fixture;
    const auto package = fixture.Install();

    int opened_fd = -1;
    std::vector<std::string> warnings;
    flm::oga::HipEpUsageLockHooks hooks;
    hooks.flock_file = [&](int fd, int op) {
        opened_fd = fd;
        std::error_code error;
        fs::remove(fixture.marker(), error);
        return ::flock(fd, op);
    };
    hooks.warn = [&](std::string_view text) { warnings.emplace_back(text); };

    const std::string text =
        Throws<std::runtime_error>([&] { (void)flm::oga::AcquireHipEpUsageLockForTest(package.bin, hooks); });
    REQUIRE(Contains(text, "was removed while loading"));
    REQUIRE(opened_fd >= 0);
    REQUIRE(::fcntl(opened_fd, F_GETFD) == -1 && errno == EBADF);
    REQUIRE(warnings.empty());
}

}  // namespace

int main() {
    const struct {
        const char* name;
        void (*run)();
    } tests[] = {
        {"installs a folder the lock can find", TestInstallsAFolderTheLockCanFind},
        {"uninstall refuses while a process holds the usage lock",
         TestUninstallRefusesWhileAProcessHoldsTheUsageLock},
        {"the lock is released when the process dies", TestTheLockIsReleasedWhenTheProcessDies},
        {"loading while uninstall holds the exclusive lock fails",
         TestLoadingWhileUninstallHoldsTheExclusiveLockFails},
        {"a package flm did not install gets no lock and stays", TestAPackageFlmDidNotInstallGetsNoLockAndStays},
        {"uninstall refuses while another process installs or uninstalls",
         TestUninstallRefusesWhileAnotherProcessInstallsOrUninstalls},
        {"concurrent uninstalls remove everything once", TestConcurrentUninstallsRemoveEverythingOnce},
        {"install recovers when uninstall removes installer dir", TestInstallRecoversWhenUninstallRemovesInstallerDir},
        {"install after uninstall works", TestInstallAfterUninstallWorks},
        {"usage lock falls back when flock is unsupported", TestUsageLockFallsBackWhenFlockIsUnsupported},
        {"usage lock falls back on non-ENOENT open errors", TestUsageLockFallsBackOnNonEnoentOpenErrors},
        {"usage lock throws when removed after flock", TestUsageLockThrowsWhenRemovedAfterFlock},
        {"glibc older than the pin does not download", TestGlibcTooOldDoesNotDownload},
        {"glibc new enough installs", TestGlibcNewEnoughInstalls},
        {"other install failures keep the unzip advice", TestOtherInstallFailuresKeepTheUnzipAdvice},
        {"the built-in glibc minimum parses", TestBuiltInMinimumGlibcParses},
        {"an installed package skips the glibc check", TestInstalledPackageSkipsTheGlibcCheck},
        {"HIPEP_PKG_ROOT skips the glibc check", TestHipepPkgRootSkipsTheGlibcCheck},
        {"the real host glibc is read before download", TestRealHostGlibc},
    };
    for (const auto& test : tests) {
        const int before = g_failures;
        try {
            test.run();
        } catch (const std::exception& error) {
            std::cerr << "  EXCEPTION: " << error.what() << "\n";
            ++g_failures;
        }
        std::cout << (g_failures == before ? "ok   " : "FAIL ") << test.name << "\n";
    }
    std::cout << (g_failures == 0 ? "all tests passed" : "tests failed") << "\n";
    return g_failures == 0 ? 0 : 1;
}
