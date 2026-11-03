//===- writer.hpp - builds the programs of a kernel -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Writer builds the Program of one uC. Writers holds one Writer per uC and
// builds the ProgramSet of a kernel. The callers use only Writers: each call
// takes a UcSplit (one uC, or a split by tile) and puts each action on its uC.
//
// TWO CALLS  (Writer and Writers have the same two)
//   spread(actions)  Each inline op is its own Bundle, so the page split may
//                    fall between any two. Consecutive DmaSyncCopy (on one
//                    uC) are chained, one Bundle per chain (see COPY).
//                    Writers::spread puts each action on the uC of its tile.
//   bundle(actions)  All actions in ONE Bundle: one job, one page, one uC.
//                    Use it when the ops share the registers $r0..$r7 (READ_32
//                    and the WRITE_32_D that uses it). Writers::bundle takes
//                    one uC (UcSplit::uc_<g>) from the caller. For work on
//                    several uCs at the same time, call bundle once per uC,
//                    then barrier.
// A Bundle is the unit that is never split: one page of one uC.
//
// COPY  (DmaSyncCopy: the uC gives a chain to its DMA and waits)
//   Example: chain_6 of the aiecc ELF of vadd.
//     op:     uC_DMA_WRITE_DES_SYNC @chain_6   The core gives the chain to the
//                                              DMA and waits for the DMA.
//     chain:  BD0 -> BD1 -> BD2 ...            One BD for each block.
//     block:  9 words, 54 words, 133 words ... The DMA copies each block to the
//                                              array address of its BD.
//   WRITE_32 uses 12 B for each word. One copy by the DMA uses 20 B (op and BD)
//   and 4 B for each word. For one copy, the DMA is smaller from 3 words.
//   spread fills each page: a chain takes the room left in the page (at most
//   kUcdmaChainMax BDs) and a large copy is split where the page ends (see
//   chain()). bundle does not split a copy: the consecutive copies of a
//   bundle are one DES_SYNC.
//
// NOT USED: UC_DMA_WRITE_DES (async)
//   UC_DMA_WRITE_DES $rH starts a chain and does not wait; WAIT_UC_DMA $rH
//   waits. Tried and removed (no op type in ops.hpp). MEASURED (vadd,
//   vmul, vminus): chains in flight on handles $r0..$r<D-1>, D = 1..7, were
//   2..4 us SLOWER per launch than DES_SYNC; D = 7 with 64 BDs per chain
//   only matched it. Likely reason (not measured): the uC DMA runs one
//   chain at a time, so async gains no overlap and adds the WAIT_UC_DMA ops.
//
// CALLERS  (kernel/pipeline.hpp, kernel/reset.hpp, transport/, rt/)
//   Writers::spread   The start of the cores and shims, the tokens and waits
//                     of the packets transport, the reset step
//                     (kernel/reset.hpp), the load step of both transports,
//                     the runtime sequence (rt.hpp).
//   Writers::bundle   READ_32 and the WRITE_32_D that uses its register
//                     (rt.hpp), on one uC (UcSplit::uc_<g>).
//   Writers::barrier  REMOTE_BARRIER on the uCs of a UcSplit.
// Two calls with different UcSplits can run at the same time on different
// uCs; a barrier joins them. A new split by tile is a new UcSplit value
// and one case in uc_of_tile: the calls stay the same.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/ops.hpp"
#include "launch/cert/program.hpp"
#include "launch/hw/regs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace cert {

/// The most BDs in one chain (one DES_SYNC). A library choice: the DMA runs
/// the BDs of a chain one after the other. Measured on the device (vadd,
/// vmul, vminus, us per launch): 8 -> 64 BDs saves about 1 us on every
/// launch (fewer DES_SYNC round trips); 16..128 are within noise, 256 is a
/// little slower. aiecc (AIENpuToCert.cpp) has no BD-count limit; it splits
/// only by bytes.
inline constexpr size_t kUcdmaChainMax = 64;

/// The fewest words that spread puts in a new chain on the room left in a
/// page. Less room than that: the chain starts a new page instead.
inline constexpr size_t kUcdmaMinFillWords = 64;

/// One copy by the uC DMA, and the uC waits until it is done
/// (uC_DMA_WRITE_DES_SYNC): `words` to the array address `dst`. With
/// `patch_arg`, `words` is a shim BD: XRT patches it with the address of
/// that kernel argument at launch (APPLY_OFFSET_57, see ops.hpp PATCH).
/// Each copy becomes one or more UcDmaBd (spread may split it).
struct DmaSyncCopy {
  uint32_t dst;
  std::vector<uint32_t> words;
  std::optional<uint32_t> patch_arg = std::nullopt;
};

/// One action of spread and bundle: an inline op, or a DmaSyncCopy.
using Action = std::variant<Write32, MaskWrite32, WaitTcts, Read32, Write32D, MaskPoll32, DmaSyncCopy>;

/// Builds a Program. Each Bundle is given to append(), so it never crosses a
/// page. append() does not split: a Bundle larger than a page throws. Only
/// spread splits a copy, where the page ends.
///
/// Size in the page (N = words, k = BDs of one chain, p = patched BDs):
///   action               text                              data
///   Write32              12  (WRITE_32)                    -
///   MaskWrite32          16  (MASK_WRITE_32)               -
///   WaitTcts             8   (WAIT_TCTS)                   -
///   Read32               8   (READ_32)                     -
///   Write32D             12  (WRITE_32_D)                  -
///   MaskPoll32           16  (MASK_POLL_32)                -
///   remote_barrier       8   (REMOTE_BARRIER)              -
///   DmaSyncCopy, 1 chain 4 + 8p (DES_SYNC, APPLY_OFFSET_57) 16k + 4 * (sum of N)
///
/// Example: spread({Write32{A, 1}, DmaSyncCopy{B, nine_words, 3}}), prefix "p":
///   START_JOB 1
///     WRITE_32               A, 1
///     APPLY_OFFSET_57        @p_blk0, 1, 3
///     uC_DMA_WRITE_DES_SYNC  @p_chn0
///   END_JOB
///   p_chn0:  UC_DMA_BD 0, B, @p_blk0, 9, 0, 0
///   p_blk0:  .long ...   (9 words)
class Writer {
public:
  /// `prefix` makes the chain and block names unique in one ELF.
  explicit Writer(std::string prefix) { prog_.name = std::move(prefix); }

  /// REMOTE_BARRIER $rb<id>, mask. Each uC of the mask needs the same barrier
  /// (verify V5); Writers::barrier writes it on all of them.
  void remote_barrier(uint32_t id, uint32_t mask) { put({{RemoteBarrier{id, mask}}}); }

  /// Each action in its own Bundle, in order. The consecutive copies are
  /// chained (chain()); the uC waits until a chain is done.
  void spread(const std::vector<Action> &actions) {
    std::vector<DmaSyncCopy> run; // the consecutive copies not yet written
    for (const Action &a : actions) {
      if (const DmaSyncCopy *c = std::get_if<DmaSyncCopy>(&a)) {
        run.push_back(*c);
        continue;
      }
      chain(run);
      run.clear();
      put({{to_op(a)}});
    }
    chain(run);
  }

  /// All actions in ONE Bundle (one job, never split). The consecutive copies
  /// are one DES_SYNC, each copy one whole BD (no split). Throws
  /// std::length_error when the Bundle does not fit a page or a DES_SYNC has
  /// more than kUcdmaChainMax BDs.
  void bundle(const std::vector<Action> &actions) {
    Bundle b;
    DesSync des; // the consecutive copies not yet in b
    auto flush = [&] {
      if (des.bds.empty())
        return;
      if (des.bds.size() > kUcdmaChainMax)
        throw std::length_error(std::format("cert: bundle: {} copies in one DES_SYNC, at most {}",
                                            des.bds.size(), kUcdmaChainMax));
      b.ops.push_back(std::move(des));
      des = {};
    };
    for (const Action &a : actions) {
      if (const DmaSyncCopy *c = std::get_if<DmaSyncCopy>(&a)) {
        if (!c->words.empty())
          des.bds.push_back({c->dst, c->words, c->patch_arg});
        continue;
      }
      flush();
      b.ops.push_back(to_op(a));
    }
    flush();
    put(std::move(b));
  }

  /// Return the Program (no empty job).
  Program finish() {
    if (!prog_.jobs.empty() && prog_.jobs.back().bundles.empty())
      prog_.jobs.pop_back();
    return std::move(prog_);
  }

private:
  /// The op of an inline action (not a DmaSyncCopy).
  static Op to_op(const Action &a) {
    return std::visit(
        [](const auto &o) -> Op {
          if constexpr (std::is_same_v<std::decay_t<decltype(o)>, DmaSyncCopy>)
            throw std::logic_error("cert: to_op of a DmaSyncCopy");
          else
            return o;
        },
        a);
  }

  /// Bytes left in the last job (job_budget() when it is empty).
  size_t room() const {
    if (prog_.jobs.empty() || prog_.jobs.back().bundles.empty())
      return job_budget();
    return job_budget() - std::min(job_budget(), prog_.jobs.back().bytes());
  }

  /// Copy each of `copies`, in order. The uC waits until all are done.
  /// Page fill: each chain (one DES_SYNC, one Bundle) takes the room left in
  /// the current job, so a page holds as many words as it can and the
  /// launch has fewer pages and fewer DES_SYNC. A chain ends when it has
  /// kUcdmaChainMax BDs or the page is full; a copy is split where the page
  /// ends. A new chain on less room than kUcdmaMinFillWords (or than a whole
  /// patched copy) starts a new job instead. A patched copy stays whole: the
  /// patch is at a fixed place in the BD, so a piece of it cannot be patched.
  ///
  /// Example: three copies, A = 9 words (patched), B = 4000, C = 20, start
  /// on an empty job. A job holds 8144 B. Costs: DES_SYNC 4 B, each BD 16 B,
  /// APPLY_OFFSET_57 8 B, each word 4 B. Result: 2 chains (test_cert "fill").
  ///   job 1, chain 1: BDs [A 9, B 2016]
  ///     4 + (16 + 8 + 4 * 9) + (16 + 4 * 2016) = 8144 B: the job is full.
  ///     2016 is the most words of B that fit after A, so B is split there.
  ///   job 2, chain 2: BDs [B 1984 (the rest of B), C 20]
  ///     4 + (16 + 4 * 1984) + (16 + 4 * 20) = 8052 B.
  /// Without page fill, B alone would need its own chains and pages.
  /// Measured on the device against fixed 1536-word chains of 8 BDs: up to
  /// 4 us less per launch for the ucdma transport (vadd 33.9 -> 30.4 us).
  void chain(const std::vector<DmaSyncCopy> &copies) {
    const size_t des = op_size(Opcode::uc_dma_write_des_sync);
    const size_t patch = op_size(Opcode::apply_offset_57);
    DesSync chain;
    size_t used = 0, limit = 0; // bytes of chain, its byte limit
    auto flush = [&] {
      if (chain.bds.empty())
        return;
      put({{std::move(chain)}});
      chain = {};
    };
    // Start a chain that can take `need` bytes (one BD and its words).
    auto start = [&](size_t need) {
      limit = room();
      if (limit < des + need)
        limit = job_budget();
      used = des;
    };
    for (const DmaSyncCopy &c : copies) {
      for (size_t at = 0; at < c.words.size();) {
        const size_t left = c.words.size() - at;
        const size_t pbytes = c.patch_arg ? patch : 0;
        // The smallest BD we accept now: the whole patched copy, else
        // min(left, kUcdmaMinFillWords) words.
        const size_t min_n = c.patch_arg ? left : std::min(left, kUcdmaMinFillWords);
        const size_t min_need = UcDmaBd::kSize + pbytes + 4 * min_n;
        if (!chain.bds.empty() && (chain.bds.size() == kUcdmaChainMax || used + min_need > limit))
          flush();
        if (chain.bds.empty())
          start(min_need);
        // A patched copy that is larger than a job: append() throws.
        const size_t n = c.patch_arg ? left : std::min(left, (limit - used - UcDmaBd::kSize) / 4);
        chain.bds.push_back({c.dst + (uint32_t)(sizeof(uint32_t) * at),
                             {c.words.begin() + at, c.words.begin() + at + n}, c.patch_arg});
        used += UcDmaBd::kSize + pbytes + 4 * n;
        at += n;
      }
    }
    flush();
  }

  void put(Bundle b) { append(prog_.jobs, std::move(b)); }

  Program prog_;
};

/// The uCs of one column: column c has uC kUcPerColumn*c + h, h = 0 (the
/// first uC) .. kUcPerColumn-1 (program.hpp: group G = 2 * column + half).
inline constexpr unsigned kUcPerColumn = kUcCount / launch::hw::kCols;

/// How Writers::spread puts actions on uCs, by the tile of the address,
/// and which uCs Writers::barrier holds. A tile always gets the same uC, so
/// its writes stay in order without a barrier.
///
/// uc_<g> puts every action on uC g, whatever its tile. Writers::bundle takes
/// only these (one Bundle is on one uC).
///
/// per_column and per_column_minor both give one uC to each column; they
/// differ in WHICH uC:
///   per_column        uC kUcPerColumn*col: the first (major) uC of each
///                     column (uC 0, 2, 4). With one uC per column it is
///                     uC col.
///   per_column_minor  uC kUcPerColumn*col+1: the second (minor) uC of each
///                     column (uC 1, 3, 5). It never uses uC 0, so it can run
///                     at the same time as the work of uC 0 (the next-PM copy
///                     of the ucdma transport). Needs kUcPerColumn > 1.
enum class UcSplit {
  uc_0,             ///< uC 0 for every tile (the default)
  uc_1,             ///< uC 1 for every tile
  uc_2,             ///< uC 2 for every tile
  uc_3,             ///< uC 3 for every tile
  uc_4,             ///< uC 4 for every tile
  uc_5,             ///< uC 5 for every tile
  per_column,       ///< uC 2*col              (uC 0, 2, 4 for 3 columns)
  per_column_minor, ///< uC 2*col+1            (uC 1, 3, 5 for 3 columns)
  all,              ///< uC 2*col core tiles, uC 2*col+1 mem and shim tiles (6 uCs)
  pair,             ///< uC 0 core tiles, uC 1 mem and shim tiles, every column (2 uCs)
};

/// LAUNCH_UCS: how many uCs a kernel uses, 6 (default), 2 or 1. XRT puts one
/// ert_dpu_data (24 B) per uC with code into every run's command, and the
/// Windows driver (32.0.20221.4411) fits a chain only while
/// 120 + 8*n + sum(command bytes) <= 4096: 6 uCs (160 B) fit 23 runs, less than
/// XRT's 24-run chains; at 2 uCs (64 B) or 1 (40 B) a full chain fits, so a
/// runlist of any length does (200 runs measured, vadd_vmul_bf16 README). A
/// rerun kernel has code on 1 uC only. Windows builds set it.
#ifndef LAUNCH_UCS
#define LAUNCH_UCS 6
#endif
static_assert(LAUNCH_UCS == 6 || LAUNCH_UCS == 2 || LAUNCH_UCS == 1, "cert: LAUNCH_UCS must be 6, 2 or 1");
inline constexpr unsigned kLaunchUcs = LAUNCH_UCS;

// The uC layout. uc_<g> is UcSplit value g, so there is one uc_<g> for each
// uC: add or remove uc_<g> when kUcCount changes. The masks are uint32_t.
static_assert(kUcCount >= 1 && kUcCount <= 32 && kUcCount % launch::hw::kCols == 0,
              "cert: kUcCount must be 1..32 and the same number of uCs in each column");
static_assert((unsigned)UcSplit::per_column == kUcCount, "cert: UcSplit needs exactly one uc_<g> for each uC");

/// The uC g of a UcSplit::uc_<g>; nothing for a split by tile.
constexpr std::optional<unsigned> single_uc(UcSplit s) {
  if ((unsigned)s < kUcCount)
    return (unsigned)s;
  return std::nullopt;
}

/// True when each column has a second (minor) uC, so UcSplit::per_column_minor
/// and UcSplit::all can be used. Check it with static_assert before you use
/// them.
inline constexpr bool kHasMinorUc = kUcPerColumn > 1;

/// THE rule of UcSplit: the uC that writes the tile (col, kind) under `s`.
/// Nothing when `s` has no uC for that tile (a column past the device, or no
/// minor uC). uc_mask and Writers::spread both use only this.
/// Example (3 columns, 2 uCs each), core tile of column 1:
///   uc_3 -> 3, per_column -> 2, per_column_minor -> 3, all -> 2.
constexpr std::optional<unsigned> uc_of_tile(UcSplit s, unsigned col, launch::Kind kind) {
  const unsigned major = kUcPerColumn * col; // the first uC of the column: 0, 2, 4
  const unsigned minor = major + 1;          // the second uC of the column: 1, 3, 5
  const bool in_device = col < launch::hw::kCols;
  switch (s) {
  case UcSplit::uc_0:
  case UcSplit::uc_1:
  case UcSplit::uc_2:
  case UcSplit::uc_3:
  case UcSplit::uc_4:
  case UcSplit::uc_5:
    return (unsigned)s; // every tile, any column
  case UcSplit::per_column:
    if (in_device)
      return major;
    return std::nullopt;
  case UcSplit::per_column_minor:
    if (in_device && kHasMinorUc)
      return minor;
    return std::nullopt;
  case UcSplit::all:
    if (in_device && kHasMinorUc)
      return kind == launch::Kind::core ? major : minor;
    return std::nullopt;
  case UcSplit::pair:
    if (in_device && kUcCount > 1)
      return kind == launch::Kind::core ? 0u : 1u;
    return std::nullopt;
  }
  return std::nullopt;
}

/// The uCs that `s` uses, one bit per uC (bit G = uC G): the uC of each tile
/// of the device (uc_of_tile). 0 when `s` needs a minor uC and there is none.
constexpr uint32_t uc_mask(UcSplit s) {
  uint32_t m = 0;
  for (unsigned c = 0; c < launch::hw::kCols; ++c)
    for (launch::Kind k : {launch::Kind::shim, launch::Kind::mem, launch::Kind::core})
      if (const std::optional<unsigned> g = uc_of_tile(s, c, k))
        m |= 1u << *g;
  return m;
}

/// The ids of REMOTE_BARRIER (Writers::barrier). Only rb0..rb6 are valid
/// (verify V5), so there are 7 ids, not 8.
enum class Barrier : uint32_t { rb0, rb1, rb2, rb3, rb4, rb5, rb6 };

/// One Writer for each uC of a kernel. uC 0 uses the prefix `name`; uC G > 0
/// uses g<G>_<name>, so the labels stay unique in one ELF.
class Writers {
public:
  explicit Writers(const std::string &name) {
    for (unsigned g = 0; g < kUcCount; ++g)
      w_.emplace_back(g == 0 ? name : std::format("g{}_{}", g, name));
  }

  /// Write REMOTE_BARRIER $rb<id>, uc_mask(s) on every uC of `s`.
  /// Example: barrier(Barrier::rb0, UcSplit::per_column) puts
  /// $rb0, 21 (0b010101) on uC 0, 2, 4.
  /// UcSplit::uc_<g> writes nothing: one uC needs no barrier.
  void barrier(Barrier id, UcSplit s) { barrier(id, s, {}); }

  /// The same, plus the uCs G with extra[G] true: they join the barrier.
  /// Example: barrier(Barrier::rb2, UcSplit::per_column_minor, {true}) puts
  /// $rb2, 0b101011 on uC 0, 1, 3, 5.
  void barrier(Barrier id, UcSplit s, const std::array<bool, kUcCount> &extra) {
    uint32_t mask = uc_mask(s);
    for (unsigned g = 0; g < kUcCount; ++g)
      mask |= (uint32_t)extra[g] << g;
    if (std::popcount(mask) < 2)
      return;
    for (unsigned g = 0; g < kUcCount; ++g)
      if (mask >> g & 1u)
        w_[g].remote_barrier((uint32_t)id, mask);
  }

  /// Put each action on the uC that `s` gives to its tile (uc_of), then
  /// Writer::spread on each uC. The order of the actions of one uC is kept;
  /// its consecutive copies are chained. Empty copies are skipped.
  /// Example: spread(UcSplit::uc_0, {Write32{a, 1}, WaitTcts{t, 5, 1}}) puts
  /// both on uC 0.
  void spread(UcSplit s, const std::vector<Action> &actions) {
    std::array<std::vector<Action>, kUcCount> by_uc;
    for (const Action &a : actions) {
      if (const DmaSyncCopy *c = std::get_if<DmaSyncCopy>(&a); c && c->words.empty())
        continue;
      by_uc[uc_of(s, a)].push_back(a);
    }
    for (unsigned g = 0; g < kUcCount; ++g)
      if (!by_uc[g].empty())
        w_[g].spread(by_uc[g]);
  }

  /// The same, for a vector of copies. A template, so a braced list
  /// `{DmaSyncCopy{...}, ...}` goes to the overload above with no ambiguity.
  template <std::same_as<DmaSyncCopy> C> void spread(UcSplit s, const std::vector<C> &copies) {
    spread(s, std::vector<Action>(copies.begin(), copies.end()));
  }

  /// Put all actions in ONE Bundle on the uC of `uc` (a UcSplit::uc_<g>): one
  /// job, never split. Use it for READ_32 and the WRITE_32_D that uses its
  /// register ($r0..$r7 are local to a job). The actions may be on any tile:
  /// that uC writes them all. If spread gives one of these tiles to another
  /// uC, order the two uCs with a barrier. Throws for a split by tile.
  /// Example: bundle(UcSplit::uc_2, {Read32{0, a}, Write32D{b, 0}}) puts both
  /// on uC 2.
  void bundle(UcSplit uc, const std::vector<Action> &actions) {
    const std::optional<unsigned> g = single_uc(uc);
    if (!g)
      throw std::invalid_argument(std::format("cert: bundle needs one uC (UcSplit::uc_<g>), not split {}", (int)uc));
    if (!actions.empty())
      w_[*g].bundle(actions);
  }

  /// Return the programs (no empty job).
  ProgramSet finish() {
    ProgramSet s;
    for (unsigned g = 0; g < kUcCount; ++g)
      s.uc[g] = w_[g].finish();
    return s;
  }

private:
  /// The uC of action `a` under `s`: uc_of_tile of the tile of `a`.
  /// The tile of `a` is the tile of its `addr` (the `dst` of a DmaSyncCopy,
  /// the `tile` of a WaitTcts). Throws when `s` has no uC for that tile.
  static unsigned uc_of(UcSplit s, const Action &a) {
    const uint32_t addr = std::visit(Overload{
                                         [](const WaitTcts &o) { return launch::detail::wait_tile_address(o.tile); },
                                         [](const DmaSyncCopy &o) { return o.dst; },
                                         [](const auto &o) { return o.addr; },
                                     },
                                     a);
    const launch::Located l = launch::locate(addr);
    const std::optional<unsigned> g = uc_of_tile(s, (unsigned)l.col, l.kind);
    if (!g)
      throw std::invalid_argument(std::format("cert: address {:#x} has no uC under split {}", addr, (int)s));
    return *g;
  }

  std::vector<Writer> w_;
};

} // namespace cert
