//===- types.hpp - the argument types of the runtime-sequence calls -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The small value types that a runtime sequence gives to the calls of `Rt`
// (rt.hpp): `Arg`, `ShimChannel`, `Memcpy`. They are public: a sequence uses
// them. They are in their own file so that rt/detail.hpp can use them too,
// without including rt.hpp. Include rt.hpp, not this file.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/hw/regs.hpp"

#include <array>
#include <cstdint>

namespace launch {

/// A kernel argument: its index (0, 1, 2 ... in the order of the Python
/// sequence) and the size of one element in bytes (`sizeof(float)` for fp32, 2
/// for bf16). The offsets, sizes and strides of `npu_dma_memcpy_nd` count
/// elements of this size.
///
/// Both values are required. There is no default constructor and no default
/// size, so a call that forgets the size does not compile.
struct Arg {
  unsigned index;
  uint32_t elem_bytes;
  constexpr Arg(unsigned index, uint32_t elem_bytes) : index(index), elem_bytes(elem_bytes) {}
};

/// A shim DMA channel: the shim tile of column `col`, the direction and the
/// channel number (an `aie.shim_dma_allocation`). All three are required.
struct ShimChannel {
  int col;
  DmaDir dir;
  int channel;
  constexpr ShimChannel(int col, DmaDir dir, int channel) : col(col), dir(dir), channel(channel) {}
};

/// The arguments of `npu_dma_memcpy_nd`.
struct Memcpy {
  ShimChannel metadata; ///< the shim channel of the transfer, for example A_0
  uint32_t bd_id = 0;
  Arg mem;
  std::array<uint32_t, 4> offsets = {0, 0, 0, 0};
  std::array<uint32_t, 4> sizes = {1, 1, 1, 1};
  std::array<uint32_t, 4> strides = {0, 0, 0, 0};
  bool issue_token = false;
  bool push = true; ///< false: write the BD only, do not push it to the channel queue
};

} // namespace launch
