/// \file async_console.hpp
/// \brief takes the server's console writes off the threads that serve requests
/// \note A redirected stdout or stderr is a pipe or a file that another process drains, and every
///       std::endl flushes it: the thread that logs waits for the write. `flm serve` installs a
///       Console, after which std::cout and std::cerr hand each flushed string to one writer thread
///       that writes them, in order, to the C streams. A thread's text stays whole up to its flush.
///       Text written straight to the C streams (std::fprintf) is not queued. At exit the writer
///       writes what is queued and stops; later text is written on the caller's thread.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <streambuf>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace flm::async_console {

/// the queue and the thread that empties it into the C streams; never freed, so text written
/// during static destruction still has somewhere to go
class Writer {
public:
    static Writer& instance() {
        static Writer* writer = [] {
            auto* w = new Writer;
            std::atexit([] { instance().stop(); });
            return w;
        }();
        return *writer;
    }

    /// queue `text` for `out`
    void push(std::FILE* out, std::string text) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!stopped_) {
                queue_.emplace_back(out, std::move(text));
                wake_.notify_one();
                return;
            }
        }
        std::fwrite(text.data(), 1, text.size(), out);
        std::fflush(out);
    }

    /// wait until everything queued so far is written
    void drain() {
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [this] { return (queue_.empty() && !writing_) || stopped_; });
    }

    /// write what is queued, then end the thread
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_) return;
            stopped_ = true;
            wake_.notify_one();
        }
        if (thread_.joinable()) thread_.join();
    }

private:
    Writer() : thread_([this] { run(); }) {}

    void run() {
        std::vector<std::pair<std::FILE*, std::string>> batch;
        std::vector<std::FILE*> written;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this] { return !queue_.empty() || stopped_; });
            if (queue_.empty()) break;
            batch.swap(queue_);
            writing_ = true;
            lock.unlock();
            for (auto& [out, text] : batch) {
                std::fwrite(text.data(), 1, text.size(), out);
                if (std::find(written.begin(), written.end(), out) == written.end()) written.push_back(out);
            }
            for (std::FILE* out : written) std::fflush(out);
            batch.clear();
            written.clear();
            lock.lock();
            writing_ = false;
            if (queue_.empty()) idle_.notify_all();
        }
        idle_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable wake_, idle_;
    std::vector<std::pair<std::FILE*, std::string>> queue_;
    bool writing_ = false;
    bool stopped_ = false;
    std::thread thread_;
};

/// a std::streambuf that keeps each thread's text until that thread flushes, then queues it for `out`
class Buffer : public std::streambuf {
public:
    /// `slot` (0 or 1) keeps two buffers' text apart within a thread
    Buffer(std::FILE* out, int slot) : out_(out), slot_(slot) {}

protected:
    int_type overflow(int_type ch) override {
        if (!traits_type::eq_int_type(ch, traits_type::eof())) pending().push_back(traits_type::to_char_type(ch));
        return traits_type::not_eof(ch);
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        pending().append(s, static_cast<size_t>(n));
        return n;
    }

    int sync() override {
        std::string& text = pending();
        if (!text.empty()) Writer::instance().push(out_, std::exchange(text, {}));
        return 0;
    }

private:
    /// a thread's unflushed text, queued when the thread ends
    struct Pending {
        std::string text[2];
        std::FILE* out[2] = {stdout, stderr};
        ~Pending() {
            for (int i = 0; i < 2; ++i)
                if (!text[i].empty()) Writer::instance().push(out[i], std::move(text[i]));
        }
    };

    std::string& pending() {
        thread_local Pending p;
        p.out[slot_] = out_;
        return p.text[slot_];
    }

    std::FILE* out_;
    int slot_;
};

/// While one lives, std::cout and std::cerr write through the writer thread. Destroying it writes
/// what is queued and gives the streams their own buffers back.
class Console {
public:
    Console() : out_(stdout, 0), err_(stderr, 1) {
        Writer::instance();
        std::cout.flush();
        std::cerr.flush();
        cout_ = std::cout.rdbuf(&out_);
        cerr_ = std::cerr.rdbuf(&err_);
    }

    ~Console() {
        std::cout.flush();
        std::cerr.flush();
        Writer::instance().drain();
        std::cout.rdbuf(cout_);
        std::cerr.rdbuf(cerr_);
    }

    Console(const Console&) = delete;
    Console& operator=(const Console&) = delete;

private:
    Buffer out_, err_;
    std::streambuf* cout_ = nullptr;
    std::streambuf* cerr_ = nullptr;
};

}  // namespace flm::async_console
