// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
/// \file quiet_output.hpp
/// \brief Keep a noisy library call (aiebu's ELF patcher) off the console
#pragma once

#include <cstdio>
#include <iostream>
#include <streambuf>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace npu_utils {

/// \brief std::cout, std::cerr and (POSIX) fds 1 and 2 go nowhere while it lives
/// \note Windows: only the C++ streams are swapped, never fds 1 and 2. An engine
///       DLL has its own CRT (-MT) whose fds 1 and 2 wrap the process's console
///       handles; dup2 onto them closes those handles, and the host executable's
///       CRT, which still writes to them, then loses all output for good (flm
///       printed nothing after the engine was built). aiebu, linked into the
///       same DLL, logs through this CRT's std::cout and std::cerr, so swapping
///       their buffers is enough there.
///       POSIX: fds are process-wide, so the dup2 there silences everything and
///       restores it for every module.
class quiet_output {
public:
  quiet_output() {
    std::cout.flush();
    std::cerr.flush();
    std::fflush(stdout);
    std::fflush(stderr);
    out_buf_ = std::cout.rdbuf(&null_);
    err_buf_ = std::cerr.rdbuf(&null_);
#ifndef _WIN32
    out_ = dup(1);
    err_ = dup(2);
    null_fd_ = open("/dev/null", O_WRONLY);
    if (out_ >= 0 && err_ >= 0 && null_fd_ >= 0) {
      dup2(null_fd_, 1);
      dup2(null_fd_, 2);
    }
#endif
  }

  ~quiet_output() {
#ifndef _WIN32
    std::fflush(stdout);
    std::fflush(stderr);
    if (out_ >= 0 && err_ >= 0 && null_fd_ >= 0) {
      dup2(out_, 1);
      dup2(err_, 2);
    }
    for (int fd : {out_, err_, null_fd_})
      if (fd >= 0)
        close(fd);
#endif
    std::cout.rdbuf(out_buf_);
    std::cerr.rdbuf(err_buf_);
  }

  quiet_output(const quiet_output &) = delete;
  quiet_output &operator=(const quiet_output &) = delete;

private:
  /// a buffer that takes every character and keeps none
  struct null_buffer : std::streambuf {
    int_type overflow(int_type c) override { return traits_type::not_eof(c); }
    std::streamsize xsputn(const char *, std::streamsize n) override { return n; }
  };

  null_buffer null_;
  std::streambuf *out_buf_ = nullptr;
  std::streambuf *err_buf_ = nullptr;
#ifndef _WIN32
  int out_ = -1, err_ = -1, null_fd_ = -1;
#endif
};

} // namespace npu_utils
