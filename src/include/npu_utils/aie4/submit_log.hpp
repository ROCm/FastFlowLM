//===- submit_log.hpp - a log of the NPU submits, for a hang -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// FLM_NPU_LOG=1: npu_utils keeps the last 64 submits (runlist, runs, the NPU's
// idle time before it, the driver command count since the queue was empty at its
// first run) and prints them when a wait throws (stderr and flm_npu_log.txt in
// the working directory). For the Windows idle hang (internal notes):
// a warm call at driver command 32 after an idle NPU.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>

namespace npu_utils::detail {

class submit_log {
public:
  static submit_log &get() {
    static submit_log log;
    return log;
  }

  /// `name` (`runs` runs) submitted
  void execute(const std::string &name, size_t runs) {
    if (!on_)
      return;
    std::lock_guard lock(mutex_);
    const auto now = clock::now();
    entry &e = ring_[count_++ % ring_.size()];
    e.name = name;
    e.runs = runs;
    e.in_flight = in_flight_.size();
    e.idle_us = in_flight_.empty() && last_done_ != clock::time_point{}
                    ? std::chrono::duration<double, std::micro>(now - last_done_).count()
                    : -1;
    if (in_flight_.empty())
      queued_ = 0;
    e.first_cmd = queued_;
    queued_ += runs;
    e.t_us = std::chrono::duration<double, std::micro>(now - start_).count();
    in_flight_.insert(name);
  }
  /// `name`'s wait returned
  void done(const std::string &name) {
    if (!on_)
      return;
    std::lock_guard lock(mutex_);
    in_flight_.erase(name);
    if (in_flight_.empty())
      last_done_ = clock::now();
  }
  /// a wait of `name` threw `what`: print the log
  void fail(const std::string &name, const char *what) {
    if (!on_)
      return;
    std::lock_guard lock(mutex_);
    std::string text = "[npu_utils] submit log at the failed wait of '" + name + "': " + what + "\n" +
                       "  #           t_ms    idle_ms in_flight first_cmd   runs  cmd%32  name\n";
    const size_t first = count_ > ring_.size() ? count_ - ring_.size() : 0;
    for (size_t index = first; index < count_; ++index) {
      const entry &e = ring_[index % ring_.size()];
      char line[256];
      std::snprintf(line, sizeof line, "  %-8zu %10.3f %10.3f %5zu %10zu %6zu   %2zu..%-2zu  %s\n", index, e.t_us / 1000,
                    e.idle_us < 0 ? -1.0 : e.idle_us / 1000, e.in_flight, e.first_cmd, e.runs, e.first_cmd % 32,
                    (e.first_cmd + e.runs - 1) % 32, e.name.c_str());
      text += line;
    }
    std::fputs(text.c_str(), stderr);
    std::fflush(stderr);
    if (FILE *file = std::fopen("flm_npu_log.txt", "a")) {
      std::fputs(text.c_str(), file);
      std::fclose(file);
    }
  }

private:
  using clock = std::chrono::steady_clock;
  struct entry {
    std::string name;
    size_t runs = 0, in_flight = 0, first_cmd = 0;
    double idle_us = -1, t_us = 0;
  };
  submit_log() : on_(std::getenv("FLM_NPU_LOG") != nullptr), start_(clock::now()) {}
  bool on_;
  std::mutex mutex_;
  clock::time_point start_, last_done_{};
  std::array<entry, 64> ring_;
  size_t count_ = 0, queued_ = 0;
  std::set<std::string> in_flight_;
};

} // namespace npu_utils::detail
