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

#include "npu_utils/aie4/bind.hpp"

#include <xrt/experimental/xrt_ext.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class arena {
public:
  void reserve(const std::string &name, size_t bytes) {
    if (base_)
      throw std::logic_error("arena: reserve after allocate");
    parts_.push_back({name, {total_, bytes}});
    total_ += (bytes + 4095) / 4096 * 4096;
  }
  /// clear: zero every byte first (not for the weights, which are all written)
  void allocate(xrt::device &device, bool clear = true) {
    bo_ = xrt::ext::bo{device, std::max<size_t>(total_, 4096)};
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
    bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  void sync_to_device(const std::string &name, size_t bytes, size_t at_byte = 0) {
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
  xrt::bo bo_;
  uint8_t *base_ = nullptr;
};
