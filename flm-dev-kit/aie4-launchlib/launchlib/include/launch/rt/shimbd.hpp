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
//   6 D2_Stepsize [21:0], Data_Reuse [23:22], Iteration_Current [29:24]
//   7 Iteration_Stepsize [21:0], Iteration_Wrap [27:22], AxCache [31:28]
//   8 D3_Stepsize [31:10], IO_Coherence [9], Packet_ID [4:0]
// Data_Reuse, AxCache and IO_Coherence are the AxiAttr of the transfer (rt/axi.hpp).
// Sizes and strides are [iteration, D3, D2, D1, D0], as in mlir-aie. Index 0
// is only Iteration_Wrap = sizes[0] - 1 and Iteration_Stepsize = strides[0]
// (word 7). The BD repeat count is not here: it is in the queue push
// (Memcpy::repeat_count, Rt::npu_push_bd). The buffer length counts D3..D0.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/hw/regs.hpp"
#include "launch/rt/axi.hpp"

#include <array>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

namespace launch {

using ShimBdWords = std::array<uint32_t, 9>;

struct ShimTransfer {
  /// Sizes and strides are 5 deep: [iteration, D3, D2, D1, D0], in elements.
  /// The innermost stride is 1. The innermost size must not be 0.
  std::array<uint32_t, 5> sizes = {1, 1, 1, 1, 1};
  std::array<uint32_t, 5> strides = {0, 0, 0, 0, 0};
  uint32_t element_bits = 32;
  uint32_t offset_elements = 0; ///< constant offset in the buffer
  uint32_t burst_bytes = 512;   ///< 64, 128, 256 or 512
  int packet_id = -1;           ///< >= 0: send as packets of this id (MM2S)
  AxiAttr axi{};                ///< AxCache, Data_Reuse, IO_Coherence of the DDR access (rt/axi.hpp)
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

/// True when one run (D3..D0) walks memory straight through. The BD then
/// runs in linear mode with all wrap fields zero.
inline bool is_contiguous(const ShimTransfer &t) {
  uint64_t covered = 1;
  for (int d = 4; d >= 1; --d) {
    const uint32_t size = t.sizes[d] ? t.sizes[d] : 1;
    if (size <= 1)
      continue;
    if (d != 4 && t.strides[d] != covered)
      return false;
    covered *= size;
  }
  return true;
}

inline ShimBdWords build_shim_bd(const ShimTransfer &t) {
  ShimBdWords w{};
  check_axi(t.axi);
  if (t.element_bits == 0 || t.element_bits % 8)
    throw std::invalid_argument("element_bits must be a non-zero whole number of bytes");
  if (t.sizes[4] == 0)
    throw std::invalid_argument("the innermost size is 0 (sizes has 5 entries: [iteration, D3, D2, D1, D0])");
  uint64_t elems = 1;
  for (int i = 1; i < 5; ++i)
    elems *= t.sizes[i] ? t.sizes[i] : 1;
  const uint64_t bits = elems * t.element_bits;
  if (bits % 32)
    throw std::invalid_argument("a shim transfer must be whole 32-bit words");
  const uint64_t offset_bits = (uint64_t)t.offset_elements * t.element_bits;
  if (offset_bits % 32)
    throw std::invalid_argument("the buffer offset must be a whole 32-bit word");
  if (offset_bits / 8 > UINT32_MAX)
    throw std::invalid_argument(std::format("the buffer offset {} B is more than 4 GiB (BD word 1 is 32 bits)", offset_bits / 8));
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
    return d == 0 ? words(t.sizes[4], "size", 0) : t.sizes[4 - d];
  };
  // A step of a dimension that runs once is not used: 0, as in mlir-aie.
  auto stride = [&](int d) -> uint32_t {
    if (linear || t.sizes[4 - d] <= 1)
      return 0u;
    return words(t.strides[4 - d], "step", d);
  };
  // The iteration: Iteration_Wrap is 6 bits, Iteration_Stepsize 22 bits.
  const uint32_t iter_size = t.sizes[0] ? t.sizes[0] : 1;
  if (iter_size > 64)
    throw std::invalid_argument(std::format("iteration size {} is more than 64 (Iteration_Wrap)", iter_size));
  const uint32_t iter_step = iter_size > 1 ? words(t.strides[0], "iteration step", 4) : 0;
  if (iter_step > 0x3fffff)
    throw std::invalid_argument("the iteration step is more than the 22-bit field");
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
  w[6] = (stride(2) & 0x3fffff) | (uint32_t)t.axi.reuse << 22;
  w[7] = (iter_size - 1) << 22 | iter_step | (uint32_t)t.axi.cache << 28;
  w[8] = (stride(3) & 0x3fffff) << 10 | (uint32_t)t.axi.coherence << 9;
  if (t.packet_id >= 0) {
    if (t.packet_id > kMaxPacketId)
      throw std::invalid_argument(std::format("packet ids are 0..{}", kMaxPacketId));
    w[8] |= (uint32_t)t.packet_id;
  }
  return w;
}

} // namespace launch
