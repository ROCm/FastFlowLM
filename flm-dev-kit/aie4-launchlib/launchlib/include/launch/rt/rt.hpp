//===- rt.hpp - the runtime-sequence calls ---------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// `Rt` has the calls of the Python `runtime_sequence` of a design, with the
// names of `aiex.py`. A runtime sequence (sequence.hpp) is a C++ function that
// makes these calls. Each call writes the control code of one kernel.
//
//   Python                                  C++
//   npu_write32(address, value, column=..)  rt.npu_write32(col, row, offset, value)
//   npu_maskwrite32(..)                     rt.npu_maskwrite32(col, row, offset, value, mask)
//   npu_rtp_write(buffer, index, value)     rt.npu_rtp_write("name", index, value)
//   set_lock_value(lock, value)             rt.set_lock_value("name", value)
//   npu_dma_memcpy_nd(metadata=.., ..)      rt.npu_dma_memcpy_nd({.metadata = A_0, ..})
//   npu_writebd(..)                         rt.npu_dma_memcpy_nd({.metadata = A_0, .., .push = false})
//   npu_dma_wait(symbol)                    rt.npu_dma_wait(C_0)
//   -                                       rt.npu_rtp_write_bd_address("name", index, A_0, bd_id)
//
// `npu_rtp_write_bd_address` copies the DDR address of a shim BD (written by
// `npu_dma_memcpy_nd` with `.push = false`, so the address has the kernel argument) to two RTP words:
// word `index` = BD word 1 (address low), word `index + 1` = BD word 0
// (address high, bits 24:0, with AxUSER and KeyIdx above). A core can then
// change the address and write the BD back with a control packet. The ops are
// READ_32 $r0/$r1 and WRITE_32_D in one Bundle: the registers live only in
// one Bundle (one job, one page).
//
// `row` is the row of the design: 0 shim, 1 mem tile, 2 and up core tiles. A
// buffer or lock name (the `sym_name` in the Python design) must be in the
// package of the design; if it is not, the call throws and the build stops.
//
// The manifest has no fact of the Python runtime sequence. What only the
// sequence knows, the call gives:
//   `ShimChannel{col, dir, channel}` is the shim DMA channel of a transfer (the
//   `aie.shim_dma_allocation` of the Python name). The sequence defines one
//   constant for each name: `constexpr ShimChannel A_0{0, DmaDir::mm2s, 0};`.
//   `Arg{index, elem_bytes}` is the size of one
// element of a kernel argument, in bytes. There is no default: `Arg{1}` does not
// compile.
//   fp32 buffer: `.mem = Arg{1, sizeof(float)}`     bf16 buffer: `.mem = Arg{1, 2}`
// The caller gives the size. The library does not check it against the buffer.
// An element of less than one byte (4 bit types) cannot be given.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/formats/package.hpp"
#include "launch/hw/regs.hpp"
#include "launch/rt/shimbd.hpp"
#include "launch/hw/tile.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <format>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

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

class Rt {
public:
  Rt(cert::Writers &w, const Package &p) : w_(w), p_(p) {}

  void npu_write32(int col, int row, uint32_t offset, uint32_t value) { write32(Tile(col, row).addr(offset), value); }

  void npu_maskwrite32(int col, int row, uint32_t offset, uint32_t value, uint32_t mask) {
    w_.core_spread(kSplit, {cert::MaskWrite32{Tile(col, row).addr(offset), mask, value}});
  }

  /// Write word `index` of the buffer `name` (an RTP buffer of the design).
  void npu_rtp_write(const std::string &name, uint32_t index, uint32_t value) { write32(rtp_addr(name, index), value); }

  /// Copy the address of shim BD `bd_id` of channel `a` to words `index` (low)
  /// and `index + 1` (high, BD word 0) of the RTP buffer `name`. The BD must be
  /// written before (`npu_dma_memcpy_nd` with `.push = false`).
  void npu_rtp_write_bd_address(const std::string &name, uint32_t index, const ShimChannel &a, uint32_t bd_id) {
    const uint32_t bd = ShimTile(a.col).bd_addr(a.dir, a.channel, bd_id);
    w_.core_bundle(kSplit, {cert::Read32{0, bd + 4}, cert::Read32{1, bd}, cert::Write32D{rtp_addr(name, index), 0},
                            cert::Write32D{rtp_addr(name, index + 1), 1}});
  }

  /// Set the lock `name` (an `aie.lock` of a mem or core tile of the design) to `value`.
  void set_lock_value(const std::string &name, uint32_t value) {
    const auto l = p_.lock(name);
    if (!l)
      throw std::runtime_error("design " + p_.name + " has no lock '" + name + "'");
    const unsigned id = (unsigned)l->second.id;
    if (const std::optional<MemTile> mem = l->first.as_mem())
      write32(mem->lock_addr(id), value);
    else
      write32(l->first.as_core()->lock_addr(id), value);
  }

  /// Write the BD of `c`. If `c.push`, push it to the channel queue.
  void npu_dma_memcpy_nd(const Memcpy &c) {
    if (!c.push && c.issue_token)
      throw std::invalid_argument("npu_dma_memcpy_nd: issue_token needs push");
    const ShimChannel &a = c.metadata;
    if (a.dir != DmaDir::mm2s && a.dir != DmaDir::s2mm)
      throw std::runtime_error(std::format("npu_dma_memcpy_nd: {} is a {} channel", describe(a), hw::kDmaDirName[(int)a.dir]));
    if (c.mem.elem_bytes == 0 || c.mem.elem_bytes > UINT32_MAX / 8)
      throw std::invalid_argument(std::format("npu_dma_memcpy_nd: Arg{{{}, {}}}: the element size is not a size in bytes",
                                              c.mem.index, c.mem.elem_bytes));
    ShimTransfer t;
    t.sizes = c.sizes;
    t.strides = c.strides;
    t.element_bits = 8 * c.mem.elem_bytes; // ShimTransfer counts bits
    uint64_t off = 0;
    for (int d = 0; d < 4; ++d)
      off += (uint64_t)c.offsets[d] * (d == 3 && !c.strides[3] ? 1u : c.strides[d]);
    t.offset_elements = (uint32_t)off;
    const ShimBdWords words = build_shim_bd(t);
    w_.ucdma_spread(kSplit, {{ShimTile(a.col).bd_addr(a.dir, a.channel, c.bd_id),
                              std::vector<uint32_t>(words.begin(), words.end()), c.mem.index}});
    max_arg_ = std::max(max_arg_, c.mem.index + 1);
    if (!c.push)
      return;
    const ShimTile shim(a.col);
    const ShimTile::Chan ch = shim.chan(a.dir, a.channel);
    std::vector<cert::CoreOp> ops;
    if (c.issue_token)
      ops.push_back(cert::MaskWrite32{ch.ctrl, ShimTile::kTokenMask,
                                      ShimTile::token_field(p_.route_from({shim, Bundle::control32, 0}).id)});
    ops.push_back(cert::Write32{ch.queue, (c.bd_id & 0xf) | (c.issue_token ? 0x80000000u : 0u)});
    w_.core_spread(kSplit, ops);
  }

  /// Wait for one token of the channel `a`. The wait takes the token: a second
  /// wait for one token hangs the launch.
  void npu_dma_wait(const ShimChannel &a) {
    if (a.dir != DmaDir::mm2s && a.dir != DmaDir::s2mm)
      throw std::runtime_error(std::format("npu_dma_wait: {} is a {} channel; it issues no token", describe(a),
                                           hw::kDmaDirName[(int)a.dir]));
    w_.core_spread(kSplit, {cert::WaitTcts{ShimTile(a.col).wait_tile(), ShimTile::actor(a.dir, a.channel), 1}});
  }

  /// The number of kernel arguments that the sequence uses.
  unsigned max_arg() const { return max_arg_; }

private:
  static std::string describe(const ShimChannel &a) {
    return std::format("shim channel {{column {}, {} {}}}", a.col, hw::kDmaDirName[(int)a.dir], a.channel);
  }

  /// The address of word `index` of the buffer `name`.
  uint32_t rtp_addr(const std::string &name, uint32_t index) const {
    const auto b = p_.buffer(name);
    if (!b)
      throw std::runtime_error("design " + p_.name + " has no buffer '" + name + "'");
    return b->first.addr(b->second.address + 4 * index);
  }

  void write32(uint32_t addr, uint32_t value) { w_.core_spread(kSplit, {cert::Write32{addr, value}}); }

  /// The runtime sequence runs on uC 0.
  static constexpr cert::UcSplit kSplit = cert::UcSplit::one;

  cert::Writers &w_;
  const Package &p_;
  unsigned max_arg_ = 0;
};

/// A runtime sequence: the calls of one design. `sequences()` (the host program's sequence.hpp)
/// maps an app name to its function.
using SequenceFn = std::function<void(Rt &)>;
using SequenceMap = std::map<std::string, SequenceFn>;

} // namespace launch
