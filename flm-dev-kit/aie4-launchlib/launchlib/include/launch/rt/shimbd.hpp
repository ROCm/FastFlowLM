//===- shimbd.hpp - the 9-word AIE4 shim buffer descriptor --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The words of a data BD of a shim tile (adapted from the development tree
// npu_utils/shim_bd.hpp, which follows AIEDmaToNpu.cpp of mlir-aie). The DDR
// address is not in the words: APPLY_OFFSET_57 adds it when the kernel starts.
// Word layout (DMA_BDn_0..8):
//   0 base address high      1 base address low (bytes)   2 buffer length (words)
//   3 burst [25:24], D1_Wrap [23:12], D2_Wrap [11:0]
//   4 D0_Wrap [30:19]        5 Enable_Packet [31], D1_Stepsize [21:0]
//   6 D2_Stepsize [21:0], Iteration_Current [29:24]
//   7 Iteration_Stepsize [21:0], Iteration_Wrap [27:22] (0 here)
//   8 D3_Stepsize [31:10], Packet_ID [4:0]
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/hw/regs.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <format>
#include <string>

namespace launch {

using ShimBdWords = std::array<uint32_t, 9>;

struct ShimTransfer {
  /// Sizes and strides are 4 deep, the outer dimension first, in elements.
  /// The innermost stride is 1.
  std::array<uint32_t, 4> sizes = {1, 1, 1, 1};
  std::array<uint32_t, 4> strides = {0, 0, 0, 0};
  uint32_t element_bits = 32;
  uint32_t offset_elements = 0; ///< constant offset in the buffer
  uint32_t burst_bytes = 512;   ///< 64, 128, 256 or 512
  int packet_id = -1;           ///< >= 0: send as packets of this id (MM2S)
};

inline uint32_t burst_encoding(uint32_t burst_bytes) {
  switch (burst_bytes) {
  case 64: return 0;
  case 128: return 1;
  case 256: return 2;
  case 512: return 3;
  }
  throw std::invalid_argument(std::format("shim burst length must be 64, 128, 256 or 512, got {}", burst_bytes));
}

/// True when the transfer walks memory straight through. The BD then runs
/// in linear mode with all wrap fields zero.
inline bool is_contiguous(const ShimTransfer &t) {
  uint64_t covered = 1;
  for (int d = 3; d >= 0; --d) {
    const uint32_t size = t.sizes[d] ? t.sizes[d] : 1;
    if (size <= 1)
      continue;
    if (d != 3 && t.strides[d] != covered)
      return false;
    covered *= size;
  }
  return true;
}

inline ShimBdWords build_shim_bd(const ShimTransfer &t) {
  ShimBdWords w{};
  if (t.element_bits == 0 || t.element_bits % 8)
    throw std::invalid_argument("element_bits must be a non-zero whole number of bytes");
  uint64_t elems = 1;
  for (uint32_t s : t.sizes)
    elems *= s ? s : 1;
  const uint64_t bits = elems * t.element_bits;
  if (bits % 32)
    throw std::invalid_argument("a shim transfer must be whole 32-bit words");
  const uint64_t offset_bits = (uint64_t)t.offset_elements * t.element_bits;
  if (offset_bits % 32)
    throw std::invalid_argument("the buffer offset must be a whole 32-bit word");
  w[0] = 0;
  w[1] = (uint32_t)(offset_bits / 8);
  w[2] = (uint32_t)(bits / 32);

  // The BD counts 32-bit words: the D0 wrap and the D1..D3 steps (D0 has no
  // step: it is contiguous). The transfer counts elements. Thus multiply by
  // element_bits / 32, as getHardwareStridesWraps of mlir-aie does. Only a
  // count that gives whole words is possible.
  auto words = [&](uint64_t elements, const char *what, int d) -> uint32_t {
    const uint64_t b = elements * t.element_bits;
    if (b % 32)
      throw std::invalid_argument(std::format("D{} {}: {} elements of {} bits are not whole 32-bit words", d, what,
                                              elements, t.element_bits));
    return (uint32_t)(b / 32);
  };
  const bool linear = is_contiguous(t);
  auto size = [&](int d) -> uint32_t {
    if (linear)
      return 0u;
    return d == 0 ? words(t.sizes[3], "size", 0) : t.sizes[3 - d];
  };
  // A step of a dimension that runs once is not used: 0, as in mlir-aie.
  auto stride = [&](int d) -> uint32_t {
    if (linear || t.sizes[3 - d] <= 1)
      return 0u;
    return words(t.strides[3 - d], "step", d);
  };
  for (int d = 0; d < 3; ++d)
    if (size(d) > 0xfff)
      throw std::invalid_argument(std::format("D{} size is more than the 12-bit field", d));
  w[3] = (burst_encoding(t.burst_bytes) & 3) << 24;
  w[3] |= (size(1) & 0xfff) << 12;
  w[3] |= size(2) & 0xfff;
  w[4] = (size(0) & 0xfff) << 19;
  w[5] = stride(1) & 0x3fffff;
  if (t.packet_id >= 0)
    w[5] |= 1u << 31;
  w[6] = stride(2) & 0x3fffff;
  w[7] = 0;
  w[8] = (stride(3) & 0x3fffff) << 10;
  if (t.packet_id >= 0) {
    if (t.packet_id > kMaxPacketId)
      throw std::invalid_argument(std::format("packet ids are 0..{}", kMaxPacketId));
    w[8] |= (uint32_t)t.packet_id;
  }
  return w;
}

} // namespace launch
