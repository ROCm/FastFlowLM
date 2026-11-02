//===- q4nx_file.hpp - model.q4nx (safetensors) tensors by name -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// model.q4nx is a safetensors file (u64 header length, JSON header, data):
// every Q4_K tensor already in the engine's chunk layout
// (the development tree convert_q4nx / convert.py -p aie_next).
//
//===----------------------------------------------------------------------===//

#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

class q4nx_file {
#ifdef _WIN32
  // FILE_FLAG_NO_BUFFERING is O_DIRECT: sector-aligned offsets, sizes and buffers
  using file = HANDLE;
  static inline const file NO_FILE = INVALID_HANDLE_VALUE;
  static file open_file(const std::string &path, bool direct) {
    return CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                       direct ? FILE_FLAG_NO_BUFFERING : FILE_ATTRIBUTE_NORMAL, nullptr);
  }
  static void close_file(file f) { CloseHandle(f); }
  static int64_t pread_file(file f, void *dst, uint64_t bytes, uint64_t offset) {
    OVERLAPPED at{};
    at.Offset = (DWORD)offset;
    at.OffsetHigh = (DWORD)(offset >> 32);
    DWORD got = 0;
    if (!ReadFile(f, dst, (DWORD)std::min<uint64_t>(bytes, 1u << 30), &got, &at))
      return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
    return got;
  }
  static void *aligned_new(size_t align, size_t bytes) { return _aligned_malloc(bytes, align); }
  static void aligned_delete(void *p) { _aligned_free(p); }
#else
  using file = int;
  static constexpr file NO_FILE = -1;
  static file open_file(const std::string &path, bool direct) {
    return ::open(path.c_str(), direct ? O_RDONLY | O_DIRECT : O_RDONLY);
  }
  static void close_file(file f) { ::close(f); }
  static int64_t pread_file(file f, void *dst, uint64_t bytes, uint64_t offset) {
    return ::pread(f, dst, bytes, (off_t)offset);
  }
  static void *aligned_new(size_t align, size_t bytes) { return std::aligned_alloc(align, bytes); }
  static void aligned_delete(void *p) { std::free(p); }
#endif

public:
  struct tensor {
    std::string dtype;
    std::vector<size_t> shape;
    uint64_t offset = 0, bytes = 0; // in the file
  };

  explicit q4nx_file(const std::string &path) : path_(path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
      throw std::runtime_error("cannot open " + path);
    uint64_t n = 0;
    f.read((char *)&n, 8);
    std::string text(n, '\0');
    f.read(text.data(), (std::streamsize)n);
    const nlohmann::json h = nlohmann::json::parse(text);
    for (auto it = h.begin(); it != h.end(); ++it) {
      if (it.key() == "__metadata__")
        continue;
      tensor t;
      t.dtype = it.value()["dtype"].get<std::string>();
      t.shape = it.value()["shape"].get<std::vector<size_t>>();
      const auto off = it.value()["data_offsets"].get<std::vector<uint64_t>>();
      t.offset = 8 + n + off[0];
      t.bytes = off[1] - off[0];
      tensors_.emplace(it.key(), t);
    }
    fd_ = open_file(path, false);
    if (fd_ == NO_FILE)
      throw std::runtime_error("cannot open " + path);
    // the weights stay resident, so the file does not fit in the page cache:
    // one buffered stream gives ~1 GB/s, direct reads ~2.4 (-1: buffered only)
    direct_fd_ = open_file(path, true);
  }
  ~q4nx_file() {
    if (fd_ != NO_FILE)
      close_file(fd_);
    if (direct_fd_ != NO_FILE)
      close_file(direct_fd_);
  }
  q4nx_file(const q4nx_file &) = delete;
  q4nx_file &operator=(const q4nx_file &) = delete;

  const tensor &at(const std::string &name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end())
      throw std::runtime_error("model.q4nx has no tensor " + name);
    return it->second;
  }

  /// Tensor `name` into dst, which must hold `bytes` (its whole size): checked.
  void read(const std::string &name, void *dst, size_t bytes) const {
    const tensor &t = at(name);
    if (t.bytes != bytes)
      throw std::runtime_error(name + ": " + std::to_string(t.bytes) + " bytes in the file, " + std::to_string(bytes) +
                               " expected");
    if (direct_fd_ != NO_FILE && read_direct(t.offset, (uint8_t *)dst, bytes))
      return;
    uint64_t got = 0;
    while (got < bytes) {
      const int64_t r = pread_file(fd_, (char *)dst + got, bytes - got, t.offset + got);
      if (r <= 0)
        throw std::runtime_error("short read of " + name);
      got += (uint64_t)r;
    }
  }
  template <typename T> std::vector<T> vec(const std::string &name) const {
    std::vector<T> v(at(name).bytes / sizeof(T));
    read(name, v.data(), v.size() * sizeof(T));
    return v;
  }

private:
  /// [offset, offset + bytes) of the file into dst by O_DIRECT reads of 16 MiB
  /// through this thread's aligned buffer (a BO's mapping refuses direct I/O).
  /// False if the device refuses them.
  bool read_direct(uint64_t offset, uint8_t *dst, uint64_t bytes) const {
    constexpr uint64_t ALIGN = 4096, BLOCK = 16ull << 20;
    struct bounce_buffer {
      uint8_t *p = static_cast<uint8_t *>(aligned_new(ALIGN, BLOCK));
      ~bounce_buffer() { aligned_delete(p); }
    };
    thread_local bounce_buffer bounce;
    const uint64_t end = offset + bytes;
    for (uint64_t at = offset & ~(ALIGN - 1); at < end; at += BLOCK) {
      const uint64_t want = std::min(BLOCK, (end - at + ALIGN - 1) & ~(ALIGN - 1));
      uint64_t got = 0;
      while (got < want) {
        const int64_t r = pread_file(direct_fd_, bounce.p + got, want - got, at + got);
        if (r < 0 && at == (offset & ~(ALIGN - 1)) && got == 0)
          return false;
        if (r <= 0)
          break; // end of file: the tail is shorter than ALIGN
        got += (uint64_t)r;
      }
      const uint64_t from = std::max(at, offset), to = std::min(at + BLOCK, end);
      if (at + got < to)
        throw std::runtime_error("short read of " + path_);
      std::memcpy(dst + (from - offset), bounce.p + (from - at), to - from);
    }
    return true;
  }

  std::string path_;
  std::map<std::string, tensor> tensors_;
  file fd_ = NO_FILE, direct_fd_ = NO_FILE;
};
