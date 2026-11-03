//===- transport/ucdma_strategy.hpp - the uC-DMA transport ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// `load` copies, for each tile, the PM and DM images, the BDs, the lock values
// and the start queues of the DMA channels with uC-DMA chains, spread by tile
// over the uCs of kLoadSplit (all 6, or the 3 major uCs on Windows). A tile
// always gets the same uC, so its state is in place before its start queues.
// Barrier rb2 (the same uCs) waits for every tile; then uC 0 starts the cores.
//
// On Windows (cert::kMajorUcsOnly) the reset part uses the major uCs only, so
// the helpers below are not in rb1. Do not use ucdma on Windows.
//
// The PM of the next app is copied by the minor uC of the column of each core
// (cert::UcSplit::per_column_minor), after rb2, at the same time as the
// runtime sequence on uC 0. uC 0 waits for it at barrier rb3 after the runtime
// sequence. There are two barriers for the helpers:
//   rb1 (reset part, every uC): every core is in reset before the helpers
//       start, so no core runs from the bank that they write.
//   rb3 (wait_next_pm, uC 0 and the helpers): uC 0 waits for the copy. On
//       each helper it comes right after its copy (a helper has nothing else).
//
// The strategy keeps no state.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/transport/strategy.hpp"

#include <cstdint>
#include <vector>

namespace launch::detail {

class UcdmaStrategy final : public TransportStrategy {
public:
  void load(KernelContext &k) override {
    k.w.spread(kLoadSplit, load_copies(k));
    k.w.barrier(cert::Barrier::rb2, kLoadSplit); // every tile is in place
    start_cores(k);
  }

  void write_next_pm(KernelContext &k) override { k.w.spread(kNextPmSplit, next_pm_copies(k)); }

  void wait_next_pm(KernelContext &k) override { k.w.barrier(cert::Barrier::rb3, kNextPmSplit, {true}); } // + uC 0

private:
  using Copies = std::vector<cert::DmaSyncCopy>;

  /// The state of the app, in this order, so on each uC a tile gets its
  /// images, BDs and locks before its start queues.
  static Copies load_copies(const KernelContext &k) {
    Copies out;
    for (const auto &[tile, core] : k.run.cores)
      for (const Image &im : core.bank[k.run_bank])
        if (!im.pm || k.load_pm)
          out.push_back({im.pm ? tile.pm_addr(im.offset) : tile.addr(im.offset), im.words});
    for_each_init(k.run, [&](const TileInit &i) {
      for (const CdoWrite &b : i.bd)
        out.push_back({b.addr, b.data});
    });
    for_each_init(k.run, [&](const TileInit &i) {
      for (const CdoWrite &l : i.lock)
        out.push_back({l.addr, {l.data[0]}});
    });
    for_each_init(k.run, [&](const TileInit &i) {
      for (const CdoWrite &q : i.start_queue)
        out.push_back({q.addr, {q.data[0]}});
    });
    return out;
  }

  /// Core_Control = 1 of each core with a program, on uC 0.
  static void start_cores(KernelContext &k) {
    std::vector<cert::Action> ops;
    for (const auto &[tile, core] : k.run.cores)
      if (core.program)
        ops.push_back(cert::Write32{tile.core_control(), hw::kCoreControlEnable});
    k.w.spread(cert::UcSplit::uc_0, ops);
  }

  /// The PM images of the next app, in its bank.
  static Copies next_pm_copies(const KernelContext &k) {
    Copies out;
    for (const auto &[tile, core] : k.next->cores)
      for (const Image &im : core.bank[k.next_bank])
        if (im.pm)
          out.push_back({tile.pm_addr(im.offset), im.words});
    return out;
  }

  /// The uCs of the load, by tile: all of them, or the major uCs on Windows
  /// (same rule as the reset part, kResetSplit).
  static constexpr cert::UcSplit kLoadSplit =
      cert::kMajorUcsOnly ? cert::UcSplit::per_column : cert::UcSplit::all;

  /// The uCs that copy the PM of the next app: the minor uC of each column.
  /// They have nothing else to do after the reset part, and uC 0 is not one
  /// of them.
  static constexpr cert::UcSplit kNextPmSplit = cert::UcSplit::per_column_minor;

  static_assert(cert::kHasMinorUc, "ucdma: the next-PM copy needs a minor uC in each column");
  static_assert(!(cert::uc_mask(kNextPmSplit) & 1u), "ucdma: the next-PM helpers must not include uC 0");
  // The helpers must be in the barriers of the reset part (rb1, see above).
  static_assert((cert::uc_mask(kNextPmSplit) & ~cert::uc_mask(cert::UcSplit::all)) == 0,
                "ucdma: the next-PM helpers need the reset barriers");
};

} // namespace launch::detail
