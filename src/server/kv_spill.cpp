/// \file kv_spill.cpp
/// \brief see kv_spill.hpp
#include "kv_spill.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

#include "prefix_slot_cache.hpp"

namespace fs = std::filesystem;

namespace flm::kv_spill {
namespace {
constexpr const char* kPrefix = "flm-";
constexpr const char* kExtension = ".kvspill";

fs::path utf8_path(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string path_utf8(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

unsigned long current_pid() {
#ifdef _WIN32
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(getpid());
#endif
}

/// a file this feature wrote: <hash>.kvspill or <hash>.kvspill.tmp
bool is_spill_file(const fs::path& p) {
    const std::string name = path_utf8(p.filename());
    const auto ends_with = [&](const std::string& tail) { return name.size() > tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0; };
    return ends_with(kExtension) || ends_with(std::string(kExtension) + ".tmp");
}

/// delete the spill files of a folder, then the folder if that left it empty
void empty_folder(const fs::path& dir, bool remove_dir) {
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (it->is_regular_file(e) && is_spill_file(it->path())) fs::remove(it->path(), e);
    }
    if (remove_dir) fs::remove(dir, ec);  // fails, as it should, when something else is in it
}

/// the pid of a flm-<pid> folder name, 0 when it is not one
unsigned long folder_pid(const std::string& name) {
    const std::string prefix = kPrefix;
    if (name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0 || name.size() > prefix.size() + 10) return 0;
    unsigned long pid = 0;
    for (size_t i = prefix.size(); i < name.size(); i++) {
        if (name[i] < '0' || name[i] > '9') return 0;
        pid = pid * 10 + static_cast<unsigned long>(name[i] - '0');
    }
    return pid;
}

// flm serve stops on Ctrl+C / SIGTERM without unwinding (no destructor runs), so the folder is emptied from here
std::mutex exit_mutex;
std::string exit_dir;  // the folder to empty when the process is stopped; empty: none (not open, or closed)

void empty_on_exit() {
    std::lock_guard<std::mutex> lock(exit_mutex);
    if (exit_dir.empty()) return;
    empty_folder(utf8_path(exit_dir), true);
    exit_dir.clear();
}

#ifdef _WIN32
BOOL WINAPI on_console_event(DWORD) {
    empty_on_exit();
    return FALSE;  // the next handler runs as before (the default one ends the process)
}

/// exit_mutex held
void install_exit_cleanup() {
    static bool installed = false;
    if (!installed) installed = SetConsoleCtrlHandler(on_console_event, TRUE) != 0;
}
#else
constexpr int kExitSignals[] = {SIGINT, SIGTERM, SIGHUP};
struct sigaction previous_actions[std::size(kExitSignals)];
std::atomic<pid_t> owner_pid{0};  // the process whose cleanup thread reads the pipe (a forked child is another one)
std::atomic<int> exit_pipe_write{-1};

extern "C" void on_exit_signal(int sig) {
    // only async-signal-safe calls here: the cleanup thread does the work
    if (getpid() != owner_pid.load()) {
        // a forked child that has no cleanup thread of its own: stop as it would have without this handler
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    const int saved = errno;
    const unsigned char byte = static_cast<unsigned char>(sig);
    if (write(exit_pipe_write.load(), &byte, 1) < 0) {}
    errno = saved;
}

void exit_cleanup_thread(int read_fd) {
    unsigned char sig = 0;
    while (read(read_fd, &sig, 1) < 0 && errno == EINTR) {}
    empty_on_exit();
    // then stop the way the process would have without this handler
    for (size_t i = 0; i < std::size(kExitSignals); i++) {
        if (kExitSignals[i] == sig) sigaction(sig, &previous_actions[i], nullptr);
    }
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, sig);
    pthread_sigmask(SIG_UNBLOCK, &set, nullptr);
    raise(sig);
}

/// exit_mutex held
void install_exit_cleanup() {
    const pid_t self = getpid();
    const pid_t owner = owner_pid.load();
    if (owner == self) return;
    int fds[2];
    if (pipe2(fds, O_CLOEXEC) != 0) return;
    std::thread(exit_cleanup_thread, fds[0]).detach();
    exit_pipe_write.store(fds[1]);
    owner_pid.store(self);
    if (owner != 0) return;  // a forked child: the handlers (and the actions before them) came with the fork
    for (size_t i = 0; i < std::size(kExitSignals); i++) {
        struct sigaction action = {};
        action.sa_handler = on_exit_signal;
        action.sa_flags = SA_RESTART;
        sigemptyset(&action.sa_mask);
        if (sigaction(kExitSignals[i], nullptr, &previous_actions[i]) != 0) continue;
        if (previous_actions[i].sa_handler == SIG_IGN) continue;  // nohup and the like: still ignored
        sigaction(kExitSignals[i], &action, nullptr);
    }
}
#endif
} // namespace

bool process_alive(unsigned long pid) {
    if (pid == 0) return false;
#ifdef _WIN32
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!process) return GetLastError() == ERROR_ACCESS_DENIED;  // runs, but as another user
    DWORD code = 0;
    const bool running = GetExitCodeProcess(process, &code) && code == STILL_ACTIVE;
    CloseHandle(process);
    return running;
#else
    if (pid > static_cast<unsigned long>(std::numeric_limits<pid_t>::max())) return false;  // kill() would take it for a process group
    return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

bool SpillDir::open(const std::string& root, size_t max_bytes, std::string& error) {
    const fs::path base = utf8_path(root);
    const fs::path own = base / (kPrefix + std::to_string(current_pid()));
    std::error_code ec;
    fs::create_directories(own, ec);
    if (ec || !fs::is_directory(own, ec)) {
        error = "cannot create " + path_utf8(own) + (ec ? ": " + ec.message() : std::string());
        return false;
    }
    // a server that had this pid before us is gone, so whatever it left is stale
    empty_folder(own, false);
    orphans_ = 0;
    for (fs::directory_iterator it(base, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        const unsigned long pid = folder_pid(path_utf8(it->path().filename()));
        if (pid == 0 || pid == current_pid() || !it->is_directory(e) || process_alive(pid)) continue;
        empty_folder(it->path(), true);
        orphans_++;
    }
    dir_ = path_utf8(own);
    max_bytes_ = max_bytes;
    {
        std::lock_guard<std::mutex> lock(exit_mutex);
        exit_dir = dir_;
        install_exit_cleanup();
    }
    return true;
}

std::string SpillDir::file_for(const std::string& identity) const {
    std::ostringstream name;
    name << std::hex << std::setw(16) << std::setfill('0') << prefix_hash_bytes(identity.data(), identity.size(), 0xcbf29ce484222325ull) << kExtension;
    return path_utf8(utf8_path(dir_) / name.str());
}

int SpillDir::prune(const std::string& keep) {
    if (!enabled()) return 0;
    struct file_t {
        fs::path path;
        fs::file_time_type written;
        uintmax_t bytes;
    };
    std::vector<file_t> files;
    uintmax_t total = 0;
    std::error_code ec;
    const fs::path kept = utf8_path(keep);
    for (fs::directory_iterator it(utf8_path(dir_), ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (!it->is_regular_file(e) || path_utf8(it->path().extension()) != kExtension) continue;
        const uintmax_t bytes = it->file_size(e);
        if (e) continue;
        files.push_back({it->path(), it->last_write_time(e), bytes});
        total += bytes;
    }
    // oldest first; the file just written stays (spill() already kept it within the budget)
    std::sort(files.begin(), files.end(), [](const file_t& a, const file_t& b) { return a.written < b.written; });
    int removed = 0;
    for (const auto& f : files) {
        if (total <= max_bytes_) break;
        if (f.path == kept) continue;
        std::error_code e;
        if (fs::remove(f.path, e)) {
            total -= f.bytes;
            removed++;
        }
    }
    return removed;
}

void SpillDir::close() {
    if (!enabled()) return;
    {
        std::lock_guard<std::mutex> lock(exit_mutex);
        if (exit_dir == dir_) exit_dir.clear();
    }
    empty_folder(utf8_path(dir_), true);
    dir_.clear();
}

} // namespace flm::kv_spill
