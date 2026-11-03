//===- arena.hpp - one BO cut into named parts ------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A sequence names a tensor as (buffer of the call, byte offset), so one BO is
// one buffer of the call. Parts are 4 KiB aligned and kept in reserve order, so every
// layer of a kind has its parts at the same offsets and one sequence serves all.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"

#include <xrt/experimental/xrt_ext.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#ifdef _MSC_VER
#include <immintrin.h>
#endif
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// Write [p, p + bytes) back to memory and drop it from the CPU caches: the
/// NPU reads lines a CPU cache still holds at about half speed.
inline void flush_cpu_caches(const void *p, size_t bytes) {
  uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)63;
  const uintptr_t end = reinterpret_cast<uintptr_t>(p) + bytes;
#ifdef _MSC_VER
  // no inline asm on MSVC x64
  for (; a < end; a += 64)
    _mm_clflushopt(reinterpret_cast<void *>(a));
  _mm_sfence();
#else
  for (; a < end; a += 64)
    asm volatile("clflushopt %0" : "+m"(*reinterpret_cast<volatile char *>(a)));
  asm volatile("sfence" ::: "memory");
#endif
}

class arena {
public:
  arena() = default;
  arena(arena &&) = default;
  /// The old BO goes before the memory under it.
  arena &operator=(arena &&other) noexcept {
    bo_ = std::move(other.bo_);
    memory_ = std::move(other.memory_);
    parts_ = std::move(other.parts_);
    total_ = std::exchange(other.total_, 0);
    base_ = std::exchange(other.base_, nullptr);
    return *this;
  }
  ~arena() { bo_ = xrt::bo(); }

  /// Bytes that arenas may still take in memory of the process, made a BO
  /// with xrt::ext::bo(userptr), instead of BOs the driver allocates: Windows
  /// caps the driver's BOs at half the RAM, so a model larger than that goes
  /// partly in each. An arena that fits in what is left takes it (and gives
  /// it back when freed). Pinned user memory counts to RLIMIT_MEMLOCK on Linux.
  static inline std::atomic<size_t> user_memory_left{0};

  void reserve(const std::string &name, size_t bytes) {
    if (base_)
      throw std::logic_error("arena: reserve after allocate");
    parts_.push_back({name, {total_, bytes}});
    total_ += (bytes + 4095) / 4096 * 4096;
  }
  /// clear: zero every byte first (not for the weights, which are all written)
  void allocate(xrt::device &device, bool clear = true) {
    const size_t bytes = std::max<size_t>(total_, 4096);
    size_t left = user_memory_left.load();
    while (left >= bytes && !user_memory_left.compare_exchange_weak(left, left - bytes))
      ;
    if (left >= bytes) {
      auto give_back = [bytes](void *p) {
#ifdef _MSC_VER
        _aligned_free(p);
#else
        std::free(p);
#endif
        user_memory_left += bytes;
      };
#ifdef _MSC_VER
      void *p = _aligned_malloc(bytes, 4096);
#else
      void *p = std::aligned_alloc(4096, bytes);
#endif
      if (!p) {
        user_memory_left += bytes;
        throw std::bad_alloc();
      }
      memory_ = std::shared_ptr<void>(p, give_back);
      try {
        bo_ = xrt::ext::bo{device, p, bytes};
      } catch (const std::exception &) { // refused (a pin limit): the driver's BO
        memory_.reset();
        user_memory_left = 0;
        bo_ = xrt::ext::bo{device, bytes};
      }
    } else {
      bo_ = xrt::ext::bo{device, bytes};
    }
    base_ = bo_.map<uint8_t *>();
    if (clear) {
      std::memset(base_, 0, total_);
      sync_to_device();
    }
  }
  template <typename T = uint8_t> T *ptr(const std::string &name) { return reinterpret_cast<T *>(base_ + at(name).first); }
  size_t offset(const std::string &name) const { return at(name).first; }
  size_t bytes(const std::string &name) const { return at(name).second; }
  bool has(const std::string &name) const {
    for (const auto &p : parts_)
      if (p.first == name)
        return true;
    return false;
  }
  /// Part `name` as a sequence names it, this arena being buffer `arg` of the call.
  Bind bind(unsigned arg, const std::string &name, size_t at_byte = 0) const { return {arg, offset(name) + at_byte}; }
  xrt::bo &bo() { return bo_; }
  size_t total() const { return total_; }

  void sync_to_device() {
    flush_cpu_caches(base_, total_);
    bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  void sync_to_device(const std::string &name, size_t bytes, size_t at_byte = 0) {
    flush_cpu_caches(base_ + offset(name) + at_byte, bytes);
    bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, offset(name) + at_byte);
  }
  void sync_from_device(const std::string &name, size_t bytes, size_t at_byte = 0) {
    bo_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, offset(name) + at_byte);
  }

private:
  const std::pair<size_t, size_t> &at(const std::string &name) const {
    for (const auto &p : parts_)
      if (p.first == name)
        return p.second;
    throw std::out_of_range("arena: no part " + name);
  }
  std::vector<std::pair<std::string, std::pair<size_t, size_t>>> parts_;
  size_t total_ = 0;
  std::shared_ptr<void> memory_; // user_memory: what bo_ is made of (bo_ goes first)
  xrt::bo bo_;
  uint8_t *base_ = nullptr;
};
