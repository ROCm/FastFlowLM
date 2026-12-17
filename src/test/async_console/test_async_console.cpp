/// \file test_async_console.cpp
/// \brief async_console.hpp: lines from many threads arrive whole and in each thread's order, a
///        thread that logs does not wait for a sink nobody reads until 16 MiB are queued, text a
///        thread logs after its own buffers are gone still arrives, and a Console gives std::cout
///        its own buffer back. No NPU needed.
#include "utils/async_console.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <ostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define flm_pipe(fds) _pipe(fds, 1 << 12, _O_BINARY)
#define flm_fdopen _fdopen
#define flm_read _read
#define flm_close _close
#else
#include <unistd.h>
#define flm_pipe(fds) pipe(fds)
#define flm_fdopen fdopen
#define flm_read read
#define flm_close close
#endif

using namespace flm::async_console;

namespace {
int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            failures++;                                                             \
        }                                                                           \
    } while (0)

std::string read_all(std::FILE* f) {
    std::fflush(f);
    std::rewind(f);
    std::string text;
    char chunk[4096];
    for (size_t n; (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0;) text.append(chunk, n);
    return text;
}

// Every line is "<thread> <index> <padding>", written in pieces, so a torn line shows.
void lines_whole_and_in_order() {
    std::FILE* sink = std::tmpfile();
    Buffer buffer(sink, 0);
    std::ostream os(&buffer);
    constexpr int kThreads = 8, kLines = 500;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t)
        threads.emplace_back([&os, t] {
            for (int i = 0; i < kLines; ++i) os << t << ' ' << i << ' ' << std::string(40, 'x') << std::endl;
        });
    for (auto& th : threads) th.join();
    Writer::instance().drain();

    std::istringstream in(read_all(sink));
    std::map<int, int> next;
    int count = 0;
    for (std::string line; std::getline(in, line); ++count) {
        std::istringstream fields(line);
        int t = -1, i = -1;
        std::string pad;
        fields >> t >> i >> pad;
        CHECK(pad == std::string(40, 'x'));
        CHECK(t >= 0 && t < kThreads && i == next[t]);
        next[t] = i + 1;
    }
    CHECK(count == kThreads * kLines);
    std::fclose(sink);
}

// The writer stalls on a full pipe; the logging thread still returns, and nothing is lost once it is read.
void logger_does_not_wait_for_the_sink() {
    int fds[2];
    CHECK(flm_pipe(fds) == 0);
    std::FILE* sink = flm_fdopen(fds[1], "wb");
    Buffer buffer(sink, 0);
    std::ostream os(&buffer);
    const std::string line = std::string(1000, 'y') + "\n";
    constexpr int kLines = 1000;  // far more than a pipe holds
    std::atomic<bool> done{false};
    std::thread logger([&] {
        for (int i = 0; i < kLines; ++i) os << line << std::flush;
        done = true;
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!done && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(done.load());
    size_t total = 0;
    std::thread reader([&] {
        char chunk[1 << 16];
        for (int n; total < line.size() * kLines && (n = flm_read(fds[0], chunk, sizeof(chunk))) > 0;) total += n;
    });
    logger.join();
    Writer::instance().drain();
    reader.join();
    CHECK(total == line.size() * kLines);
    std::fclose(sink);
    flm_close(fds[0]);
}

// Past the queue's byte limit a logging thread waits for the writer; once the pipe is read it finishes.
void logger_waits_past_the_queue_limit() {
    int fds[2];
    CHECK(flm_pipe(fds) == 0);
    std::FILE* sink = flm_fdopen(fds[1], "wb");
    Buffer buffer(sink, 0);
    std::ostream os(&buffer);
    const std::string line = std::string((1 << 16) - 1, 'z') + "\n";
    const size_t lines = 2 * Writer::kMaxQueuedBytes / line.size();
    std::atomic<bool> done{false};
    std::thread logger([&] {
        for (size_t i = 0; i < lines; ++i) os << line << std::flush;
        done = true;
    });
    std::this_thread::sleep_for(std::chrono::seconds(1));
    CHECK(!done.load());
    size_t total = 0;
    std::thread reader([&] {
        static char chunk[1 << 16];
        for (int n; total < line.size() * lines && (n = flm_read(fds[0], chunk, sizeof(chunk))) > 0;) total += n;
    });
    logger.join();
    Writer::instance().drain();
    reader.join();
    CHECK(total == line.size() * lines);
    std::fclose(sink);
    flm_close(fds[0]);
}

// A thread_local that logs from its destructor, after the thread's own text buffer is destroyed.
std::ostream* late_os = nullptr;
struct LateLogger {
    ~LateLogger() { *late_os << "late line" << std::endl; }
};

void text_after_the_thread_buffer_is_gone_still_arrives() {
    std::FILE* sink = std::tmpfile();
    Buffer buffer(sink, 0);
    std::ostream os(&buffer);
    late_os = &os;
    std::thread([&] {
        thread_local LateLogger late;  // constructed first, so destroyed after the text buffer
        (void)&late;
        os << "early line" << std::endl;
    }).join();
    Writer::instance().drain();
    CHECK(read_all(sink) == "early line\nlate line\n");
    std::fclose(sink);
}

void console_restores_cout() {
    std::streambuf* before = std::cout.rdbuf();
    {
        Console console;
        CHECK(std::cout.rdbuf() != before);
        std::cout << "async_console: a line through the writer" << std::endl;
    }
    CHECK(std::cout.rdbuf() == before);
}
}  // namespace

int main() {
    lines_whole_and_in_order();
    logger_does_not_wait_for_the_sink();
    logger_waits_past_the_queue_limit();
    text_after_the_thread_buffer_is_gone_still_arrives();
    console_restores_cout();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("async_console: all checks passed\n");
    return 0;
}
