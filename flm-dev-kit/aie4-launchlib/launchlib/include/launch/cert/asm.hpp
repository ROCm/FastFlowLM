//===- asm.hpp - a control program as aiebu assembly text -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The assembly text of a ProgramSet (the syntax of `aiebu-asm -t aie4`).
// write_elf (elf.hpp) does not use it. Use it to read a program, and for the
// reference test: tests/test_elf_ref.cpp gives this text to libaiebu.a and
// compares the ELF with the ELF of write_elf, byte for byte.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/hw/hw_gen.hpp"

#include <cstdint>
#include <format>
#include <iterator>
#include <string>

namespace cert {

namespace detail {
/// The text of the program of one uC (one group): `head`, the jobs, EOF, the
/// chains and the blocks. Jobs are numbered from `job` + 1; `job` is updated.
inline std::string asm_group(const Program &p, const std::string &head, size_t &job) {
  std::string o = head;
  std::string chains, blocks;
  unsigned next_chain = 0, next_block = 0;
  const std::string align = std::format(".align {}\n", kAlign);
  const auto out = std::back_inserter(o);
  const auto print = Overload{
      [&](const Write32 &op) {
        std::format_to(out, "  WRITE_32               {:#010x}, {:#010x}\n", op.addr, op.value);
      },
      [&](const MaskWrite32 &op) {
        std::format_to(out, "  MASK_WRITE_32          {:#010x}, {:#010x}, {:#010x}\n", op.addr, op.mask,
                       op.value);
      },
      [&](const WaitTcts &op) {
        std::format_to(out, "  WAIT_TCTS              {}, {}, {}\n", op.tile, op.actor, op.count);
      },
      [&](const DesSync &op) {
        const std::string chn = std::format("{}_chn{}", p.name, next_chain++);
        chains += "  " + align + chn + ":\n";
        for (size_t i = 0; i < op.bds.size(); ++i) {
          const UcDmaBd &bd = op.bds[i];
          const std::string blk = std::format("{}_blk{}", p.name, next_block++);
          if (bd.patch_arg)
            std::format_to(out, "  APPLY_OFFSET_57        @{}, 1, {}\n", blk, *bd.patch_arg);
          std::format_to(std::back_inserter(chains), "  UC_DMA_BD       0, {:#010x}, @{}, {}, 0, {}\n", bd.dst,
                         blk, bd.words.size(), i + 1 < op.bds.size() ? 1 : 0);
          blocks += blk + ":\n";
          for (uint32_t w : bd.words)
            std::format_to(std::back_inserter(blocks), "  .long           {:#010x}\n", w);
          blocks += "  " + align;
        }
        o += "  uC_DMA_WRITE_DES_SYNC  @" + chn + '\n';
      },
      [&](const RemoteBarrier &op) {
        std::format_to(out, "  REMOTE_BARRIER         $rb{}, {}\n", op.id, op.mask);
      },
      [&](const Read32 &op) { std::format_to(out, "  READ_32                $r{}, {:#010x}\n", op.reg, op.addr); },
      [&](const Write32D &op) { std::format_to(out, "  WRITE_32_D             {}, {:#010x}, {}\n", Write32D::kFlags, op.addr, op.reg); },
      [&](const Nop &) { o += "  NOP\n"; },
      [&](const MaskPoll32 &op) {
        std::format_to(out, "  MASK_POLL_32           {:#010x}, {:#010x}, {:#010x}\n", op.addr, op.mask, op.value);
      },
  };
  for (size_t i = 0; i < p.jobs.size(); ++i) {
    std::format_to(out, "{}START_JOB {}\n", align, ++job);
    for (const Bundle &b : p.jobs[i].bundles)
      for (const Op &op : b.ops)
        std::visit(print, op);
    o += "END_JOB\n\n.eop\n\n"; // aiebu writes the EOF
  }
  o += "EOF\n\n;\n; Data (chains)\n;\n\n" + chains + "\n;\n; Data\n;\n\n" + blocks;
  return o;
}
} // namespace detail

/// The assembly text of the programs of one kernel (the syntax of `aiebu-asm`,
/// target aie4). Numbers are decimal; addresses and data are {:#010x}.
///
/// One group (`.attach_to_group G`) for each uC that has a job; an empty
/// Program is not printed (V7). The first group printed also has
/// `.partition 3column`. Each group has its own EOF and data sections. The
/// jobs are numbered 1, 2, ... across all the groups.
///
/// Labels: in job order, each DesSync gets the next <name>_chn<N> and each of
/// its BDs the next <name>_blk<M>. A patched BD gets APPLY_OFFSET_57 @blk
/// before the DES_SYNC. The chains (the BD records) and then the blocks (the
/// words) are printed after EOF, in the same order.
inline std::string asm_text(const ProgramSet &s) {
  std::string o;
  size_t job = 0;
  for (unsigned g = 0; g < kUcCount; ++g) {
    if (s.uc[g].jobs.empty())
      continue;
    const std::string part = o.empty() ? std::format(".partition {}column\n", launch::hw::kCols) : "";
    const std::string head = std::format(";\n; Code\n;\n\n{}.attach_to_group {}\n\n", part, g);
    o += detail::asm_group(s.uc[g], head, job);
  }
  return o;
}

} // namespace cert
