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
//   -                                       rt.lock_acquire("name", value)
//   -                                       rt.lock_release("name", value)
//   -                                       rt.buffer_addr("name", index, words)
//   -                                       rt.shim_bd_addr(A_0, bd_id, word)
//   -                                       rt.npu_push_bd(A_0, bd_id)
//   -                                       rt.npu_uc_bundle({cert::Read32{..}, cert::Write32D{..}, ..})
//   -                                       rt.npu_write32_chain({{rt.buffer_addr("name", 0), v}, ..})
//   -                                       rt.uc(cert::uc(g))  /  rt.uc(cert::UcSplit::per_column)
//   -                                       rt.barrier(cert::Barrier::rb4, mask)
//
// UC CHOICE  (uc, barrier)
//   `rt.uc(s)` sets the uC(s) of the next calls (default uc_0). Call it as often
//   as needed. The calls of one uC run in program order; the calls of
//   different uCs run in parallel with no order. The sequence must order them:
//   `rt.barrier(id, mask)` (REMOTE_BARRIER, rb4..rb6; rb0..rb3 are the
//   library's). Each uC in `mask` must reach the barrier, else the launch hangs.
//   A wait (npu_dma_wait) must be on the uC that gets the tokens of that shim:
//   the major uC of the column of the Controller32 of the design's Control32 ->
//   Controller32 route (detail::token_uc). npu_dma_wait throws if it is not.
//
// AXI ATTRIBUTES  (Memcpy::axi, rt/axi.hpp)
//   `.axi = {.cache = AxCache::.., .reuse = DataReuse::.., .coherence = IoCoherence::..}`
//   tags the DDR access of the BD (AxCache, Data_Reuse, IO_Coherence). The
//   default is the reset value of each field, so a call without `.axi` makes
//   the same BD as before. Put `.axi` last in the braces (C++20 designators keep
//   the order of the members; `.axi` is the last member of Memcpy, `.burst_bytes`
//   is the one before it: 64, 128, 256 or 512, default 512).
//   The flags are in BD words 6..8. A core that rewrites only words 0..2 at run
//   time (rtp_write_bd_address, vpick) keeps them. A rewrite of words 6..8 must
//   carry the flags itself.
//
// GENERIC CALLS  (npu_uc_bundle, buffer_addr, shim_bd_addr)
//   This file has only generic calls. An action made of these calls (for
//   example: copy words from address to address, copy a BD address to an
//   RTP) is a free function: in rt/actions.hpp (`launch::actions`) when it is
//   reusable, or in the sequence of the one design that needs it (the host
//   program's sequence.hpp). So a new action needs no new call in this file.
//
// NO CONTROL PACKET  (lock_acquire + actions::npu_addr_to_addr + npu_push_bd)
//   A core writes new BD words into a buffer of its own tile (or a mem tile),
//   then releases a lock. The uC waits for that lock with `lock_acquire`: a
//   MASK_POLL_32 on the Lock_Request address of the lock (AIE4 arch spec v1.6,
//   §3.4.4.4, Table 3-20, p.107). Each read of that address is one acquire try;
//   bit 0 of the read is 1 when it succeeds. Then `actions::npu_addr_to_addr` copies the
//   words to the shim BD (READ_32 + WRITE_32_D, no route) and `npu_push_bd`
//   starts it. So the core needs no packet route to the shim TileControl.
//
// ONE BUNDLE  (npu_uc_bundle)
//   `npu_uc_bundle(ops)` puts any ops (cert::Read32, Write32D, Write32,
//   MaskWrite32 ...) in one Bundle on one uC. Use it when a WRITE_32_D needs
//   the $rN of a READ_32: the registers $r0..$r7 live only in one Bundle (one
//   job, one page). The uC has no add, multiply or branch (aiebu of XRT 2.27:
//   "Invalid operation:add"), so a Bundle only moves words.
//
// ONE DMA CHAIN  (npu_write32_chain)
//   Each npu_write32 or npu_rtp_write is one WRITE_32 (12 B). `npu_write32_chain(words)`
//   writes the {address, value} words as ONE uC DMA chain (DES_SYNC): about 4 B a
//   word and one wait. The words of one chain have NO order (SPEC 8.2.5); the
//   chain is done before the next call starts. So a word that must come after
//   another (a reset release, a lock value, a start) goes in a later chain or call.
//   A run of consecutive addresses shorter than kChainMinRun words is written as
//   plain WRITE_32: a BD of N words is 16 + 4N B, a WRITE_32 is 12 B a word.
//   MEASURED conv1d L1 (12 single words): chain and plain take the same time.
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
#include "launch/hw/tile.hpp"
#include "launch/rt/detail.hpp"
#include "launch/rt/shimbd.hpp"
#include "launch/rt/types.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace launch {

// Arg, ShimChannel, Memcpy: rt/types.hpp. The helpers (not API): rt/detail.hpp.

class Rt {
public:
  Rt(cert::Writers &w, const Package &p, cert::UcSplit s = cert::UcSplit::uc_0) : w_(w), p_(p), split_(s) {}

  void npu_write32(int col, int row, uint32_t offset, uint32_t value) { write32(Tile(col, row).addr(offset), value); }

  void npu_maskwrite32(int col, int row, uint32_t offset, uint32_t value, uint32_t mask) {
    w_.spread(split_, {cert::MaskWrite32{Tile(col, row).addr(offset), mask, value}});
  }

  /// Write word `index` of the buffer `name` (an RTP buffer of the design).
  void npu_rtp_write(const std::string &name, uint32_t index, uint32_t value) { write32(rtp_addr(name, index), value); }

  /// Set the lock `name` (an `aie.lock` of a mem or core tile of the design) to `value`.
  void set_lock_value(const std::string &name, uint32_t value) {
    const auto [tile, id] = find_lock(name);
    if (const std::optional<MemTile> mem = tile.as_mem())
      write32(mem->lock_addr(id), value);
    else
      write32(tile.as_core()->lock_addr(id), value);
  }

  /// Acquire the lock `name` (mem or core tile): wait until lock >= value, then
  /// subtract value. The uC tries again and again (MASK_POLL_32 on the
  /// Lock_Request address, bit 0 = success); only this job waits.
  void lock_acquire(const std::string &name, int value) {
    if (value < 1)
      throw std::invalid_argument(std::format("lock_acquire: value {} is not 1 or more", value));
    lock_request(name, true, -value);
  }

  /// Release the lock `name`: add value. Unlike set_lock_value it is a lock
  /// request, so it is safe while the core waits on the same lock (a write of
  /// the lock value needs "no other outstanding requests to this lock":
  /// §3.4.2.5, pp.99-100).
  void lock_release(const std::string &name, int value) {
    if (value < 1)
      throw std::invalid_argument(std::format("lock_release: value {} is not 1 or more", value));
    lock_request(name, false, value);
  }

  /// The array address of word `index` of the buffer `name`. Throws if words
  /// `index` .. `index + words - 1` are not all in the buffer.
  uint32_t buffer_addr(const std::string &name, uint32_t index, uint32_t words = 1) const {
    if (const auto b = p_.buffer(name); b && uint64_t(index) + words > b->second.bytes / 4)
      throw std::out_of_range(std::format("buffer_addr: words {}..{} past the end of '{}' ({} bytes)", index,
                                          index + words - 1, name, b->second.bytes));
    return rtp_addr(name, index);
  }

  /// The array address of word `word` of shim BD `bd_id` of channel `a`
  /// (word 0 address high, 1 address low, 2 length ...: shimbd.hpp).
  static uint32_t shim_bd_addr(const ShimChannel &a, uint32_t bd_id, uint32_t word = 0) {
    constexpr uint32_t kWords = std::tuple_size_v<ShimBdWords>; // DMA_BDn_0..8
    if (word >= kWords)
      throw std::out_of_range(std::format("shim_bd_addr: word {} is not 0..{}", word, kWords - 1));
    return ShimTile(a.col).bd_addr(a.dir, a.channel, bd_id) + 4 * word;
  }

  /// Put `ops` in one Bundle on one uC (see ONE BUNDLE above): a READ_32 $rN
  /// and the WRITE_32_D that uses $rN must be in the same call. Throws under
  /// a split by tile (the uC of the ops is not known).
  void npu_uc_bundle(const std::vector<cert::Action> &ops) { w_.bundle(split_, ops); }

  /// Write `words` ({array address, value}) as one uC DMA chain, with no order among them
  /// (see ONE DMA CHAIN above). Words at consecutive addresses join one copy.
  void npu_write32_chain(const std::vector<cert::Write32> &words) {
    std::vector<cert::DmaSyncCopy> runs;
    for (const cert::Write32 &w : words) {
      if (!runs.empty() && runs.back().dst + 4 * (uint32_t)runs.back().words.size() == w.addr)
        runs.back().words.push_back(w.value);
      else
        runs.push_back(cert::DmaSyncCopy{w.addr, {w.value}});
    }
    // The plain words first, then the long runs as one chain (no order in a chain).
    std::vector<cert::Action> acts;
    for (const cert::DmaSyncCopy &r : runs)
      if (r.words.size() < kChainMinRun)
        for (size_t i = 0; i < r.words.size(); ++i)
          acts.push_back(cert::Write32{r.dst + 4 * (uint32_t)i, r.words[i]});
    for (cert::DmaSyncCopy &r : runs)
      if (r.words.size() >= kChainMinRun)
        acts.push_back(std::move(r));
    if (!acts.empty())
      w_.spread(split_, acts);
  }

  /// A shorter run of npu_write32_chain is plain WRITE_32 (see ONE DMA CHAIN).
  static constexpr size_t kChainMinRun = 8;

  /// Put the next calls on the uC(s) of `s` (see UC CHOICE above).
  void uc(cert::UcSplit s) { split_ = s; }

  /// REMOTE_BARRIER `id` on each uC of `mask` (bit G = uC G). Only rb4..rb6:
  /// rb0..rb3 are for reset, load and the next PM (cert::Barrier).
  void barrier(cert::Barrier id, uint32_t mask) {
    if (id < cert::Barrier::rb4)
      throw std::invalid_argument(std::format("barrier: rb{} is for the library; use rb4..rb6", (uint32_t)id));
    w_.barrier(id, mask);
  }

  /// Push shim BD `bd_id` to the queue of channel `a` (start it). With
  /// `issue_token`, the channel sends a task-complete token (npu_dma_wait).
  /// The BD runs `repeat_count` + 1 times (0: once).
  void npu_push_bd(const ShimChannel &a, uint32_t bd_id, bool issue_token = false, uint32_t repeat_count = 0) {
    detail::check_data_channel(a, "npu_push_bd");
    if (repeat_count > 0xfff)
      throw std::invalid_argument(std::format("npu_push_bd: repeat_count {} is more than 4095", repeat_count));
    const ShimTile shim(a.col);
    shim.bd_addr(a.dir, a.channel, bd_id); // throws for a wrong BD
    const ShimTile::Chan ch = shim.chan(a.dir, a.channel);
    std::vector<cert::Action> ops;
    if (issue_token) // set the token route first
      ops.push_back(cert::MaskWrite32{ch.ctrl, ShimTile::kTokenMask,
                                      ShimTile::token_field(p_.route_from({shim, Bundle::control32, 0}).id)});
    ops.push_back(cert::Write32{ch.queue, (bd_id & 0xf) | repeat_count << 16 | (issue_token ? 0x80000000u : 0u)});
    w_.spread(split_, ops);
  }

  /// Write the BD of `c`. If `c.push`, push it to the channel queue.
  void npu_dma_memcpy_nd(const Memcpy &c) {
    if (!c.push && (c.issue_token || c.repeat_count))
      throw std::invalid_argument("npu_dma_memcpy_nd: issue_token and repeat_count need push");
    const ShimChannel &a = c.metadata;
    detail::check_data_channel(a, "npu_dma_memcpy_nd");
    const ShimBdWords words = detail::memcpy_bd_words(c);
    w_.spread(split_, {cert::DmaSyncCopy{ShimTile(a.col).bd_addr(a.dir, a.channel, c.bd_id),
                                  std::vector<uint32_t>(words.begin(), words.end()), c.mem.index}});
    args_.insert(c.mem.index);
    if (c.push)
      npu_push_bd(a, c.bd_id, c.issue_token, c.repeat_count);
  }

  /// Wait for one token of the channel `a`. The wait takes the token: a second
  /// wait for one token hangs the launch. Throws if the uC of the wait is not
  /// the uC that gets the tokens of that shim (detail::token_uc).
  void npu_dma_wait(const ShimChannel &a) {
    detail::check_data_channel(a, "npu_dma_wait", "; it issues no token");
    const unsigned want = detail::token_uc(p_, a.col);
    const std::optional<unsigned> got = cert::uc_of_tile(split_, (unsigned)a.col, Kind::shim);
    if (got != want)
      throw std::invalid_argument(std::format("npu_dma_wait: the tokens of {} go to uC {}, the wait is on uC {}; "
                                              "call uc(cert::uc({})) first",
                                              detail::describe(a), want, got ? std::to_string(*got) : "none", want));
    w_.spread(split_, {cert::WaitTcts{ShimTile(a.col).wait_tile(), ShimTile::actor(a.dir, a.channel), 1}});
  }

  /// The kernel arguments that the sequence uses.
  const std::set<unsigned> &args() const { return args_; }

private:
  /// The address of word `index` of the buffer `name`.
  uint32_t rtp_addr(const std::string &name, uint32_t index) const {
    const auto b = p_.buffer(name);
    if (!b)
      throw std::runtime_error("design " + p_.name + " has no buffer '" + name + "'");
    return b->first.addr(b->second.address + 4 * index);
  }

  void write32(uint32_t addr, uint32_t value) { w_.spread(split_, {cert::Write32{addr, value}}); }

  /// The tile and id of the lock `name`.
  std::pair<Tile, unsigned> find_lock(const std::string &name) const {
    const auto l = p_.lock(name);
    if (!l)
      throw std::runtime_error("design " + p_.name + " has no lock '" + name + "'");
    return {l->first, (unsigned)l->second.id};
  }

  /// MASK_POLL_32 on the Lock_Request address of lock `name`: try until bit 0 is 1.
  void lock_request(const std::string &name, bool acquire, int change) {
    const auto [tile, id] = find_lock(name);
    w_.spread(split_, {cert::MaskPoll32{detail::lock_request_addr(tile, id, acquire, change), 1, 1}});
  }

  cert::Writers &w_;
  const Package &p_;
  /// The uCs of the next calls (uc()). UcSplit::uc_0 (default): all on uC 0, so the
  /// calls run in order with no barrier. uc_<g>: all on uC g. A split by tile
  /// puts each call on the uC of its tile; the caller then orders the calls
  /// on different uCs. npu_uc_bundle (and so the actions that use it) is one
  /// Bundle on one uC, so it throws under a split by tile.
  cert::UcSplit split_;
  std::set<unsigned> args_;
};

/// A runtime sequence: the calls of one design. `sequences()` (the host program's sequence.hpp)
/// maps an app name to its function.
using SequenceFn = std::function<void(Rt &)>;
using SequenceMap = std::map<std::string, SequenceFn>;

} // namespace launch
