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
// takes a UcSplit and puts each op on the uC of its tile.
//
// COPY
//   Example: chain_6 of the aiecc ELF of vadd.
//     op:     uC_DMA_WRITE_DES_SYNC @chain_6   The core gives the chain to the
//                                              DMA and waits for the DMA.
//     chain:  BD0 -> BD1 -> BD2 ...            One BD for each block.
//     block:  9 words, 54 words, 133 words ... The DMA copies each block to the
//                                              array address of its BD.
//   WRITE_32 uses 12 B for each word. One copy by the DMA uses 20 B (op and BD)
//   and 4 B for each word. For one copy, the DMA is smaller from 3 words.
//   Writer::ucdma splits large copies and limits a chain to
//   kUcdmaChainMax (8) BDs and kUcdmaChunkWords (1536) words.
//
// CALLERS  (kernel/pipeline.hpp, kernel/reset.hpp, transport/, rt/)
//   Writers::core_spread   Inline ops (CoreOp: WRITE_32, MASK_WRITE_32,
//                          WAIT_TCTS): the start of the cores and shims, the
//                          tokens and waits of the packets transport, the
//                          runtime sequence (rt.hpp). One Bundle per op.
//   Writers::core_bundle   Inline ops in one Bundle: READ_32 and the
//                          WRITE_32_D that uses its register (rt.hpp).
//   Writers::ucdma_spread  Copies (Copy): the reset step (kernel/reset.hpp), the load
//                          step of both transports, rt.hpp (one shim BD with
//                          a kernel argument). Writer::ucdma once per uC.
//   Writers::barrier       REMOTE_BARRIER on the uCs of a UcSplit.
// A section of inline ops and a section of copies are two calls. With
// different UcSplits they can run at the same time; a barrier joins them.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/ops.hpp"
#include "launch/cert/program.hpp"
#include "launch/hw/regs.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

/// Writer::ucdma: the most words in one chain, and the most BDs in one
/// chain. Both are library choices, not hardware limits.
///
/// kUcdmaChunkWords: 1536 words = 6 KiB. A BD and its data block must sit in
///   the same page, so one chain must fit job_budget() (8144 B). One full
///   chain is 4 + 8*16 + 1536*4 = 6276 B, which fits with room to spare.
///   Nothing requires exactly 1536. The spec BD length range is
///   [1, 32KiB-16] words (AIE4 ArchSpec v1.6, Table 8-7, p.394).
/// kUcdmaChainMax: 8 is an arbitrary choice that stays under the limit of 16
///   outstanding BDs per channel (§8.2.5, p.395). aiecc (AIENpuToCert.cpp)
///   has no BD-count limit either; it splits only by bytes
///   (cert_page_size = 8000, halving large block writes).
///
/// Changing these only changes how copies are grouped into chains.
inline constexpr size_t kUcdmaChunkWords = 1536;
inline constexpr size_t kUcdmaChainMax = 8;

/// One copy by the DMA: `words` to the array address `dst`. With
/// `patch_arg`, `words` is a shim BD: XRT patches it with the address of
/// that kernel argument at launch (APPLY_OFFSET_57, see ops.hpp PATCH).
struct Copy {
  uint32_t dst;
  std::vector<uint32_t> words;
  std::optional<uint32_t> patch_arg = std::nullopt;
};

/// An inline op of Writers::core_spread and Writers::core_bundle.
using CoreOp = std::variant<Write32, MaskWrite32, WaitTcts, Read32, Write32D>;

/// Builds a Program. Each op (or each chain of ucdma) is one Bundle given to
/// append(), so it never crosses a page. append() does not split: a Bundle
/// larger than a page throws. Only ucdma splits, by kUcdmaChunkWords.
///
/// Size in the page (N = words, k = BDs of one chain, p = patched BDs):
///   call                 text                              data
///   core(Write32)        12  (WRITE_32)                    -
///   core(MaskWrite32)    16  (MASK_WRITE_32)               -
///   core(WaitTcts)       8   (WAIT_TCTS)                   -
///   core(Read32)         8   (READ_32)                     -
///   core(Write32D)       12  (WRITE_32_D)                  -
///   remote_barrier       8   (REMOTE_BARRIER)              -
///   ucdma, a chain       4 + 8p (DES_SYNC, APPLY_OFFSET_57) 16k + 4 * (sum of N)
///
/// Example: core(Write32{A, 1}) and ucdma({{B, nine_words, 3}}), prefix "p":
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

  /// One inline op.
  void core(const CoreOp &op) { core(std::vector<CoreOp>{op}); }

  /// Inline ops, in one Bundle (one job).
  void core(const std::vector<CoreOp> &ops) {
    Bundle b;
    for (const CoreOp &op : ops)
      std::visit([&](const auto &o) { b.ops.push_back(o); }, op);
    put(std::move(b));
  }

  /// Copy each of `copies`, in order. The core waits until all are done.
  /// Splits a copy into pieces of at most kUcdmaChunkWords, then puts the
  /// pieces in chains of at most kUcdmaChainMax BDs and kUcdmaChunkWords words
  /// (one DES_SYNC each). A patched copy stays whole: the patch is at a fixed
  /// place in the BD, so a piece of it cannot be patched.
  ///
  /// A BD joins the current chain when the chain still has room (fewer DES_SYNC
  /// ops), else it starts a new chain.
  /// Example: copies of 9 (patched), 4000 and 20 words give 4 chains:
  ///   [9]  [1536]  [1536]  [928, 20]
  /// 9 + 1536 > 1536, so the first 1536 piece starts a new chain. 928 + 20
  /// fits, so the 20 joins the 928.
  void ucdma(const std::vector<Copy> &copies) {
    DesSync chain; // the BDs of the next DES_SYNC
    size_t words = 0; // the words of these BDs
    // Give `chain` to the job as one DES_SYNC, then start an empty chain.
    auto flush = [&] {
      if (chain.bds.empty())
        return;
      put({{std::move(chain)}});
      chain = {};
      words = 0;
    };
    for (const Copy &c : copies) {
      // Piece size: kUcdmaChunkWords, or the whole copy when it is patched.
      const size_t step = c.patch_arg ? c.words.size() : kUcdmaChunkWords;
      for (size_t at = 0; at < c.words.size(); at += step) {
        const size_t n = std::min(step, c.words.size() - at);
        // No room in the chain for one more BD or for n more words.
        if (chain.bds.size() == kUcdmaChainMax || words + n > kUcdmaChunkWords)
          flush();
        // One BD: piece [at, at + n) of the copy, to dst + 4 * at.
        chain.bds.push_back({c.dst + (uint32_t)(sizeof(uint32_t) * at),
                             {c.words.begin() + at, c.words.begin() + at + n}, c.patch_arg});
        words += n;
      }
    }
    flush();
  }

  /// Return the Program (no empty job).
  Program finish() {
    if (!prog_.jobs.empty() && prog_.jobs.back().bundles.empty())
      prog_.jobs.pop_back();
    return std::move(prog_);
  }

private:
  void put(Bundle b) { append(prog_.jobs, std::move(b)); }

  Program prog_;
};

/// The uCs of one column: column c has uC kUcPerColumn*c + h, h = 0 (the
/// first uC) .. kUcPerColumn-1 (program.hpp: group G = 2 * column + half).
inline constexpr unsigned kUcPerColumn = kUcCount / launch::hw::kCols;
static_assert(kUcPerColumn >= 1, "cert: a column has no uC");

/// How Writers::ucdma_spread puts copies on uCs, by the tile of the address,
/// and which uCs Writers::barrier holds. A tile always gets the same uC, so
/// its writes stay in order without a barrier.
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
  one,              ///< uC 0 for every tile
  per_column,       ///< uC 2*col              (uC 0, 2, 4 for 3 columns)
  per_column_minor, ///< uC 2*col+1            (uC 1, 3, 5 for 3 columns)
  all,              ///< uC 2*col core tiles, uC 2*col+1 mem and shim tiles (6 uCs)
};

/// True when each column has a second (minor) uC, so UcSplit::per_column_minor
/// and UcSplit::all can be used. Check it with static_assert before you use
/// them.
inline constexpr bool kHasMinorUc = kUcPerColumn > 1;

/// The uCs that `s` uses, one bit per uC (bit G = uC G). 0 when `s` needs a
/// minor uC and there is none (!kHasMinorUc).
constexpr uint32_t uc_mask(UcSplit s) {
  constexpr unsigned cols = launch::hw::kCols;
  uint32_t m = 0;
  switch (s) {
  case UcSplit::one:
    return 1u;
  case UcSplit::per_column:
    for (unsigned c = 0; c < cols; ++c)
      m |= 1u << (kUcPerColumn * c);
    return m;
  case UcSplit::per_column_minor:
    for (unsigned c = 0; kHasMinorUc && c < cols; ++c)
      m |= 1u << (kUcPerColumn * c + 1);
    return m;
  case UcSplit::all:
    for (unsigned c = 0; kHasMinorUc && c < cols; ++c)
      m |= 3u << (kUcPerColumn * c);
    return m;
  }
  return 0;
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
  /// UcSplit::one writes nothing: one uC needs no barrier.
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

  /// Copy each of `copies` on its uC (the tile of `dst` under `s`): one
  /// Writer::ucdma call per uC, in the order of `copies`. Each call ends
  /// with DES_SYNC, so the copies are done (every write has its response)
  /// before the next op of that uC.
  void ucdma_spread(UcSplit s, const std::vector<Copy> &copies) {
    std::array<std::vector<Copy>, kUcCount> by_uc;
    for (const Copy &c : copies) {
      if (c.words.empty())
        continue;
      by_uc[uc_of(s, c.dst)].push_back(c);
    }
    for (unsigned g = 0; g < kUcCount; ++g)
      if (!by_uc[g].empty())
        w_[g].ucdma(std::move(by_uc[g]));
  }

  /// Put each of `ops` on its uC (the tile of its address, or the tile of a
  /// WAIT_TCTS, under `s`), in the order of `ops`.
  /// Example: core_spread(UcSplit::one, {Write32{a, 1}, WaitTcts{t, 5, 1}})
  /// puts both on uC 0.
  void core_spread(UcSplit s, const std::vector<CoreOp> &ops) {
    for (const CoreOp &op : ops)
      w_[uc_of(s, op)].core(op);
  }

  /// Put all of `ops` in one Bundle on one uC: one job, never split. Use it for
  /// READ_32 and the WRITE_32_D that uses its register ($r0..$r7 are local to
  /// a job). Throws when the ops are on different uCs under `s`.
  void core_bundle(UcSplit s, const std::vector<CoreOp> &ops) {
    if (ops.empty())
      return;
    const unsigned g = uc_of(s, ops[0]);
    for (const CoreOp &op : ops)
      if (uc_of(s, op) != g)
        throw std::invalid_argument("cert: core_bundle: the ops are on different uCs");
    w_[g].core(ops);
  }

  /// Return the programs (no empty job).
  ProgramSet finish() {
    ProgramSet s;
    for (unsigned g = 0; g < kUcCount; ++g)
      s.uc[g] = w_[g].finish();
    return s;
  }

private:
  /// The uC index (0..kUcCount-1) that writes the array address `a` under
  /// the split `s`. It looks only at the tile of `a` (its column and kind),
  /// so all addresses of one tile get the same uC.
  /// Example: a in core tile (1, 2): one -> 0, per_column -> 2,
  /// per_column_minor -> 3, all -> 2.
  /// Throws when `s` has no uC for that column.
  static unsigned uc_of(UcSplit s, uint32_t a) {
    if (s == UcSplit::one)
      return 0;
    const launch::Located l = launch::locate(a);
    const unsigned c = (unsigned)l.col;
    const unsigned g = s == UcSplit::per_column         ? kUcPerColumn * c
                       : s == UcSplit::per_column_minor ? kUcPerColumn * c + 1
                                                        : kUcPerColumn * c + (l.kind == launch::Kind::core ? 0u : 1u);
    if (g >= kUcCount || !(uc_mask(s) >> g & 1u))
      throw std::invalid_argument(std::format("cert: address {:#x} has no uC", a));
    return g;
  }

  /// The uC of an inline op: the tile of its address; for WAIT_TCTS, the
  /// first address of its tile.
  static unsigned uc_of(UcSplit s, const CoreOp &op) {
    return uc_of(s, std::visit(
                        [](const auto &o) -> uint32_t {
                          if constexpr (std::is_same_v<std::decay_t<decltype(o)>, WaitTcts>)
                            return launch::detail::wait_tile_address(o.tile);
                          else
                            return o.addr;
                        },
                        op));
  }

  std::vector<Writer> w_;
};

} // namespace cert
