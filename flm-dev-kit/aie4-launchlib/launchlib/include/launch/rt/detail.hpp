//===- detail.hpp - helpers of the runtime-sequence calls -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// NOT PART OF THE API. The helpers that `Rt` (rt.hpp) uses to make its calls
// (token_uc also by the packets transport). A runtime sequence does not call them. They are in `launch::detail` (as in
// regs.hpp, elf.hpp, verify.hpp) and may change at any time.
//
// Why a file and not private members of Rt: they use no state of Rt (no
// package, no writer). As free functions they are pure: an input gives an
// address or an error. So a unit test can check them alone, and rt.hpp shows
// only the calls of a sequence.
//
// What stays in Rt (private): the helpers that need the package or the writer
// (find_lock, rtp_addr, push, write32, lock_request).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/writer.hpp"
#include "launch/formats/package.hpp"
#include "launch/hw/regs.hpp"
#include "launch/hw/tile.hpp"
#include "launch/rt/shimbd.hpp"
#include "launch/rt/types.hpp"

#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

namespace launch::detail {

/// The uC that gets the task-complete tokens of the shim of column `col`: the
/// major uC of the token column (verified 2026-11-09, mvm HW run). Throws if no route.
inline unsigned token_uc(const Package &p, int col) {
  return *cert::uc_of_tile(cert::UcSplit::per_column, (unsigned)p.token_column(col), Kind::shim);
}

/// "shim channel {column 0, mm2s 1}", for error messages.
inline std::string describe(const ShimChannel &a) {
  return std::format("shim channel {{column {}, {} {}}}", a.col, hw::kDmaDirName[(int)a.dir], a.channel);
}

/// Throws if `a` is not a data channel (MM2S or S2MM). `call` names the caller
/// in the message; `why` (optional) is added at the end of it.
inline void check_data_channel(const ShimChannel &a, const char *call, const char *why = "") {
  if (a.dir != DmaDir::mm2s && a.dir != DmaDir::s2mm)
    throw std::runtime_error(
        std::format("{}: {} is a {} channel{}", call, describe(a), hw::kDmaDirName[(int)a.dir], why));
}

/// The 9 shim BD words of `c` (npu_dma_memcpy_nd). Throws if the element size
/// is not a size in bytes.
/// The offset in elements is sum(offsets[d] * strides[d]), but a stride 0 on
/// the innermost dimension (index 4) counts as 1 (it is then a plain offset).
inline ShimBdWords memcpy_bd_words(const Memcpy &c) {
  if (c.mem.elem_bytes == 0 || c.mem.elem_bytes > UINT32_MAX / 8)
    throw std::invalid_argument(std::format("npu_dma_memcpy_nd: Arg{{{}, {}}}: the element size is not a size in bytes",
                                            c.mem.index, c.mem.elem_bytes));
  ShimTransfer t;
  t.sizes = c.sizes;
  t.strides = c.strides;
  t.element_bits = 8 * c.mem.elem_bytes; // ShimTransfer counts bits
  t.packet_id = c.packet_id;
  t.burst_bytes = c.burst_bytes;
  t.axi = c.axi;
  uint64_t off = 0;
  for (int d = 0; d < 5; ++d)
    off += (uint64_t)c.offsets[d] * (d == 4 && !c.strides[4] ? 1u : c.strides[d]);
  if (off > UINT32_MAX)
    throw std::invalid_argument(std::format("npu_dma_memcpy_nd: the offset of {} elements is more than 32 bits", off));
  t.offset_elements = (uint32_t)off;
  return build_shim_bd(t);
}

/// The Lock_Request address of lock `id` of `tile` (AIE4 arch spec v1.6, §3.4.4.4,
/// Table 3-20, p.107). Not the lock value register (Tile::lock_addr): a READ of
/// this address does one lock change, and the address says which one:
///   lock id  -> which 0x400 block (hw::info(kind).lock_requests)
///   bit 9    -> 1 acquire, 0 release (hw::kLockRequestAcquire)
///   bits 8:2 -> the signed change (acquire 1 is change -1)
/// Acquire is one wait-free try of "lock + change >= 0". The read returns bit 0 = 1
/// if the change was done.
/// Example: core lock 4, acquire, -1 -> base + 0xB0000 + (4 << 10) + (1 << 9) + (0x7f << 2).
inline uint32_t lock_request_addr(const Tile &tile, unsigned id, bool acquire, int change) {
  constexpr int lim = 1 << (hw::kLockRequestValueBits - 1);
  if (change < -lim || change >= lim)
    throw std::out_of_range(std::format("{}: lock change {} is not in {}..{}", tile.describe(), change, -lim, lim - 1));
  const uint32_t v = (uint32_t)change & ((1u << hw::kLockRequestValueBits) - 1);
  for (const hw::RegArray &r : hw::info(tile.kind()).lock_requests)
    if (id >= r.first && id - r.first < r.count)
      return tile.addr(r.base + (id - r.first) * r.stride) + (acquire ? hw::kLockRequestAcquire : 0) +
             (v << hw::kLockRequestValueShift);
  throw std::out_of_range(std::format("{}: lock {} does not exist", tile.describe(), id));
}

} // namespace launch::detail
