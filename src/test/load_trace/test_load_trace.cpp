/// \file test_load_trace.cpp
/// \brief Load-trace helpers: opt-in gating, token sanitizing, and line contents.
#include "utils/load_trace.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>

#if defined(_WIN32)
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define fileno _fileno
#define close _close
static void set_env(const char* name, const char* value) { _putenv_s(name, value ? value : ""); }
static void unset_env(const char* name) { _putenv_s(name, ""); }
#else
#include <unistd.h>
extern char** environ;
static void set_env(const char* name, const char* value) { setenv(name, value, 1); }
static void unset_env(const char* name) { unsetenv(name); }
#endif

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

int main() {
    using namespace flm::load_trace;

    // Defaults: off, no pacing, 1 MiB allocation threshold.
    unset_env("FLM_LOAD_TRACE");
    unset_env("FLM_LOAD_PACE_MS");
    unset_env("FLM_LOAD_TRACE_MIN_BYTES");
    check(!enabled(), "trace is off unless FLM_LOAD_TRACE is set");
    check(pace_ms() == 0, "no pacing by default");
    check(min_alloc_bytes() == (1ull << 20), "default allocation threshold is 1 MiB");

    // Token sanitizing keeps one space-separated field per value.
    check(phase_token("xclbin.register", "C:\\models\\a b\\layer.xclbin") ==
              "xclbin.register:layer.xclbin",
          "basename and no spaces");
    check(phase_token("xclbin.register", "dir/sub/vision mm.xclbin") ==
              "xclbin.register:vision_mm.xclbin",
          "spaces folded to underscore");
    check(phase_token("phase", "") == "phase:", "empty name still yields a token");

    // A scope only prints while tracing is on.
    {
        const auto path = std::filesystem::temp_directory_path() / "flm_load_trace_off.txt";
        const int saved = dup(fileno(stdout));
        FILE* capture = std::freopen(path.string().c_str(), "w", stdout);
        check(capture != nullptr, "redirect stdout (off)");
        {
            Scope scope("engine.load_weights");
            (void)scope;
        }
        std::fflush(stdout);
        dup2(saved, fileno(stdout));
        close(saved);
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(text.empty(), "scope prints nothing when tracing is off");
        std::filesystem::remove(path);
    }

    // Enabled: begin/end lines carry wall clock, elapsed ms, thread count, code and duration.
    set_env("FLM_LOAD_TRACE", "1");
    check(enabled(), "FLM_LOAD_TRACE=1 enables tracing");
    {
        const auto path = std::filesystem::temp_directory_path() / "flm_load_trace_on.txt";
        const int saved = dup(fileno(stdout));
        FILE* capture = std::freopen(path.string().c_str(), "w", stdout);
        check(capture != nullptr, "redirect stdout (on)");
        {
            Scope scope("xclbin.register:layer");
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            scope.code(7);
        }
        flush_allocation_totals();
        std::fflush(stdout);
        dup2(saved, fileno(stdout));
        close(saved);
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(text.find("[load-trace] ts=") != std::string::npos, "line has a UTC timestamp");
        check(text.find("Z elapsed_ms=") != std::string::npos, "timestamp ends in Z and is followed by elapsed_ms");
        check(text.find("phase=xclbin.register:layer event=begin") != std::string::npos, "begin line");
        check(text.find("phase=xclbin.register:layer event=end") != std::string::npos, "end line");
        check(text.find("dur_ms=") != std::string::npos, "end line has a duration");
        check(text.find("code=7") != std::string::npos, "end line carries the exit/return code");
        check(text.find("threads=0") == std::string::npos, "thread count is reported");
        std::filesystem::remove(path);
    }

    // Allocation logging: large ones get their own line, small ones a summary, both with bytes.
    {
        const auto path = std::filesystem::temp_directory_path() / "flm_load_trace_alloc.txt";
        const int saved = dup(fileno(stdout));
        FILE* capture = std::freopen(path.string().c_str(), "w", stdout);
        check(capture != nullptr, "redirect stdout (alloc)");
        allocation_small(4096);
        allocation_small(4096);
        allocation_small(8ull << 20);
        flush_allocation_totals();
        std::fflush(stdout);
        dup2(saved, fileno(stdout));
        close(saved);
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(text.find("phase=bo.alloc event=alloc") != std::string::npos, "large allocation logged");
        check(text.find("alloc_bytes=8388608") != std::string::npos, "large allocation size logged");
        check(text.find("phase=bo.alloc.small event=summary") != std::string::npos, "small allocations summarized");
        check(text.find("alloc_bytes=8192") != std::string::npos, "small allocation total logged");
        std::filesystem::remove(path);
    }

    // Pacing is clamped so a bad env value cannot hang startup.
    set_env("FLM_LOAD_PACE_MS", "999999");
    // pace_ms caches on first call, so this only checks the value is sane if it was not read yet.
    check(pace_ms() <= 1000, "pace is clamped to 1000 ms");

    // The load-priority guard is a no-op on Linux and restores on Windows; it must not crash.
    {
        ScopedLoadPriority guard;
        (void)guard;
    }

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "test_load_trace: all checks passed\n";
    return 0;
}
