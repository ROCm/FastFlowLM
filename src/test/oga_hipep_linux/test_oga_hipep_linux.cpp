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
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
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
        "9.9.9", "hipep-test.zip", "https://example.invalid/hipep-test.zip", 16, 64, "test-sha256", std::nullopt};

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
    for (int round = 0; round < 3; ++round) {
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
        REQUIRE(fixture.LockFiles().empty());
    }
}

void TestInstallAfterUninstallWorks() {
    Fixture fixture;
    fixture.Install();
    REQUIRE(fixture.Uninstall());
    const auto package = fixture.Install();
    REQUIRE(fs::is_regular_file(package.bin / "libonnxruntime-genai.so"));
    REQUIRE(flm::oga::AcquireHipEpUsageLock(package.bin).held());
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
        {"install after uninstall works", TestInstallAfterUninstallWorks},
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
