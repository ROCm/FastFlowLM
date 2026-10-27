
//===- verify.hpp - checks of a control program before aiebu ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// write_elf (elf.hpp) runs verify(set) on every build, before aiebu.
//
//   rule  on        function         check
//   V1    Program   v1_jobs          a job is not empty; its size (from the
//                                    size table of ops.hpp) is at most
//                                    job_budget()
//   V2    Program   v2_chains        a DesSync has 1..kUcdmaChainMax BDs, each
//                                    of at least 1 word, at most
//                                    kUcdmaChunkWords words in total
//   V3, V4          (the printed text: not checked; the ELF tests check
//                    the decoded ops)
//   V5    set       v5_barriers      a barrier has id 0..6 (rb0..rb6) and a
//                                    mask in 1..0x3f that holds its own uC;
//                                    for each mask, every uC of the mask has
//                                    the same sequence of ids (ids may repeat)
//   V6    set       v6_mask_writes   two uCs do not MASK_WRITE_32 one address
//                                    between the same two barriers (barriers
//                                    whose masks hold both uCs)
//   V7    set       v7_not_empty     at least one uC has a job (elf.hpp prints
//                                    only the programs that have a job)
//   V8    Program   v8_registers     READ_32 and WRITE_32_D use $r0..$r7; a
//                                    WRITE_32_D uses a register that a
//                                    READ_32 before it in its Bundle set
//
// Each rule is one function in detail::. The entry points run them in order
// and stop at the first error:
//   verify(Program)      V1, V2, V8
//   verify(ProgramSet)   V1, V2 on each uC, then V7, V5, V6
//
// V5 and V6 read one list of the barriers and mask writes (collect_items).
// A failed check throws std::runtime_error "cert: V<n>: ...".
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"

#include <array>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace cert {

namespace detail {
[[noreturn]] inline void fail(int rule, const std::string &msg) {
  throw std::runtime_error(std::format("cert: V{}: {}", rule, msg));
}

// ---- Program rules -------------------------------------------------------

/// V1: a job is not empty and fits job_budget().
inline void v1_jobs(const Program &p) {
  for (size_t j = 0; j < p.jobs.size(); ++j) {
    const Job &job = p.jobs[j];
    size_t ops = 0;
    for (const Bundle &b : job.bundles)
      ops += b.ops.size();
    if (ops == 0)
      fail(1, std::format("{}: job {} is empty", p.name, j + 1));
    if (job.bytes() > job_budget())
      fail(1, std::format("{}: job {} has {} bytes, a job holds {}", p.name, j + 1, job.bytes(), job_budget()));
  }
}

/// V2: each DesSync has 1..kUcdmaChainMax BDs of at least 1 word, and at most
/// kUcdmaChunkWords words in total.
inline void v2_chains(const Program &p) {
  for (size_t j = 0; j < p.jobs.size(); ++j)
    for (const Bundle &b : p.jobs[j].bundles)
      for (const Op &op : b.ops) {
        const auto *d = std::get_if<DesSync>(&op);
        if (!d)
          continue;
        if (d->bds.empty() || d->bds.size() > kUcdmaChainMax)
          fail(2, std::format("{}: job {}: a DES_SYNC has {} BDs (1..{})", p.name, j + 1, d->bds.size(),
                              kUcdmaChainMax));
        size_t words = 0;
        for (const DesSync::Bd &bd : d->bds) {
          if (bd.words.empty())
            fail(2, std::format("{}: job {}: a BD has no word", p.name, j + 1));
          words += bd.words.size();
        }
        if (words > kUcdmaChunkWords)
          fail(2, std::format("{}: job {}: a DES_SYNC copies {} words (at most {})", p.name, j + 1, words,
                              kUcdmaChunkWords));
      }
}

/// V8: $r0..$r7 are local to a job. A WRITE_32_D uses a register that a
/// READ_32 before it in the same Bundle set (a Bundle is never split).
inline void v8_registers(const Program &p) {
  constexpr uint32_t kRegs = 8;
  for (size_t j = 0; j < p.jobs.size(); ++j)
    for (const Bundle &b : p.jobs[j].bundles) {
      uint32_t set = 0; // bit r: $r<r> was read in this Bundle
      for (const Op &op : b.ops) {
        if (const auto *r = std::get_if<Read32>(&op)) {
          if (r->reg >= kRegs)
            fail(8, std::format("{}: job {}: READ_32 $r{} is not in $r0..$r7", p.name, j + 1, r->reg));
          set |= 1u << r->reg;
        } else if (const auto *w = std::get_if<Write32D>(&op)) {
          if (w->reg >= kRegs || !(set >> w->reg & 1))
            fail(8, std::format("{}: job {}: WRITE_32_D uses $r{}, no READ_32 before it in its Bundle", p.name,
                                j + 1, w->reg));
        }
      }
    }
}

// ---- Set rules -----------------------------------------------------------

/// A barrier or a MASK_WRITE_32 of one uC.
struct Item {
  bool barrier;
  uint32_t a, b; // barrier: id, mask; mask write: address
};
/// The barriers and the MASK_WRITE_32 of each uC, in order.
using Items = std::array<std::vector<Item>, kUcCount>;

inline Items collect_items(const ProgramSet &s) {
  Items items;
  for (unsigned g = 0; g < kUcCount; ++g)
    for (const Job &job : s.uc[g].jobs)
      for (const Bundle &b : job.bundles)
        for (const Op &op : b.ops)
          if (const auto *rb = std::get_if<RemoteBarrier>(&op))
            items[g].push_back({true, rb->id, rb->mask});
          else if (const auto *mw = std::get_if<MaskWrite32>(&op))
            items[g].push_back({false, mw->addr, 0});
  return items;
}

/// V7: at least one uC has a job.
inline void v7_not_empty(const ProgramSet &s) {
  for (const Program &p : s.uc)
    if (!p.jobs.empty())
      return;
  fail(7, std::format("{}: no uC has a job", s.uc[0].name));
}

/// V5: each barrier has id 0..6 and a mask in 1..all that holds its own uC;
/// for each mask, every uC of the mask has the same sequence of ids.
inline void v5_barriers(const ProgramSet &s, const Items &items) {
  constexpr uint32_t all = (1u << kUcCount) - 1;
  std::map<uint32_t, std::array<std::vector<uint32_t>, kUcCount>> ids; // mask -> ids of each uC
  for (unsigned g = 0; g < kUcCount; ++g)
    for (const Item &it : items[g]) {
      if (!it.barrier)
        continue;
      const uint32_t id = it.a, mask = it.b;
      if (id > 6)
        fail(5, std::format("{}: barrier id {} is not in rb0..rb6", s.uc[g].name, id));
      if (mask == 0 || (mask & ~all) || !(mask >> g & 1))
        fail(5, std::format("{}: uC {}: barrier mask {:#x} is not in 1..{:#x} or does not hold the uC",
                            s.uc[g].name, g, mask, all));
      ids[mask][g].push_back(id);
    }
  for (const auto &[mask, per] : ids) {
    int first = -1;
    for (unsigned g = 0; g < kUcCount; ++g) {
      if (!(mask >> g & 1))
        continue;
      if (first < 0)
        first = (int)g;
      else if (per[g] != per[first])
        fail(5, std::format("{}: mask {:#x}: uC {} has {} barriers, uC {} has {} (or other ids)", s.uc[0].name,
                            mask, first, per[first].size(), g, per[g].size()));
    }
  }
}

/// V6: for uCs a < b, a MASK_WRITE_32 is in segment n when n barriers whose
/// mask holds a and b come before it on its uC. Two uCs must not write one
/// address in the same segment.
inline void v6_mask_writes(const ProgramSet &s, const Items &items) {
  for (unsigned a = 0; a < kUcCount; ++a)
    for (unsigned b = a + 1; b < kUcCount; ++b) {
      const uint32_t both = (1u << a) | (1u << b);
      const auto segments = [&](unsigned g) {
        std::set<std::pair<size_t, uint32_t>> out; // (segment, address)
        size_t n = 0;
        for (const Item &it : items[g])
          if (it.barrier)
            n += (it.b & both) == both;
          else
            out.insert({n, it.a});
        return out;
      };
      const auto sa = segments(a);
      for (const auto &x : segments(b))
        if (sa.count(x))
          fail(6, std::format("{}: uC {} and uC {} both MASK_WRITE_32 {:#010x} after barrier {} of the two",
                              s.uc[0].name, a, b, x.second, x.first));
    }
}

} // namespace detail

/// V1, V2, V8 on one program.
inline void verify(const Program &p) {
  detail::v1_jobs(p);
  detail::v2_chains(p);
  detail::v8_registers(p);
}

/// V1, V2, V8 on each program, then V7, V5, V6 on the set.
inline void verify(const ProgramSet &s) {
  for (const Program &p : s.uc)
    verify(p);
  detail::v7_not_empty(s);
  const detail::Items items = detail::collect_items(s);
  detail::v5_barriers(s, items);
  detail::v6_mask_writes(s, items);
}

} // namespace cert
