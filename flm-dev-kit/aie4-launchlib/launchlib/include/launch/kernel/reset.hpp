//===- reset.hpp - the reset step: stop the array, set the routes -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The reset part of a kernel (pipeline.hpp calls `reset_part`). It is the same for
// every transport. It has two parts:
//
//   WHICH registers  `ResetTargets`, from the `ResetScope` of the recipe
//                    (`reset_targets`):
//
//     whole_array  reset, cold, chain_start: every core, every array DMA
//                  channel and every stream-switch routing register of the
//                  array (`hw::kCols` columns, rows 0 to `Tile::kLastRow`:
//                  the shim, the mem and the core tiles), from the register
//                  table (hw/hw_gen.hpp). Any kernel can run before it, also
//                  one of another ELF.
//     used_by      warm: what `prev` and `run` use (their init CDOs). A warm
//                  kernel must follow a kernel of `prev`.
//
//   HOW they are written  the same for every scope (`reset_part`). Each
//   stage function returns its writes (`RegWrites`, address -> value) for
//   the whole array. The stages are put in three groups (`reset_groups`);
//   the stages of one group are merged into one sorted list (`merge`: an
//   address in one stage only), then cut into blocks of consecutive
//   registers (`contiguous_runs`; a block of 1 is a single write).
//   `cert::Writers::spread` splits each group by uC (`kResetSplit`:
//   UcSplit::all, uC 2*col the core tiles, uC 2*col+1 the mem and shim tiles
//   of column col, all in parallel; per_column on Windows). A tile
//   stays on one uC, so its groups keep their order without a barrier. Every
//   group is uC-DMA, one chain call per group and uC. A DES_SYNC ends each
//   call, and the uC-DMA signals a task done only when every write has its
//   response (SPEC 8.2.5, p.395), so a group has landed before the next one
//   starts. Inside a group the writes have NO order (many BDs, many
//   outstanding writes), so two writes that must be ordered go in two groups:
//
//   G1  1 `reset_cores`   Core_Control = 2 (reset).
//       3a `reset_dma`    DMA_<dir>_<n>_Ctrl = 2 (Reset). Shim channels are
//                          not reset: the runtime sequence drives them.
//   B1                    barrier rb0: every core of the array is in reset
//                          before any uC changes routes (a stream can cross
//                          columns; SPEC p.283: a core in reset puts no
//                          stream data).
//   G2  2 `disable_cores` Core_Control = 0 (release; Enable = 0, the core
//                          stays paused).
//       3b `clear_dma`    DMA_<dir>_<n>_Ctrl = 0, after the reset of G1. A
//                          full word: the other fields (FoT_Mode,
//                          Controller_ID, Enable_Out_of_Order) go back to
//                          their reset value 0 (registers.tsv); no init CDO
//                          writes them (formats/package.hpp).
//       4 `reset_switches` each switch register: the value of `run`, or 0.
//                          The reset value of every routing register is 0
//                          (registers.tsv), and 0 disables the port (bit 31)
//                          and the slot (bit 8). A warm kernel skips a
//                          register that `prev` already set to the same value.
//   G3  5 `set_core_pc`   Core_PC = 0x4000 for each core of `run` if it runs
//                          from bank 1. It must land after the release (G2):
//                          in one group with it, the PC write (0x95540 sorts
//                          before Core_Control 0xA3000) can land while the
//                          core is in reset (probably lost); the bank-1 kernel
//                          (cold_vadd_b0_prep_vmul) then times out (MEASURED).
//                          SPEC 5.13.2.2 also says a PC write right after the
//                          release can be lost: the rest of G2 and its
//                          DES_SYNC are between. A write of 0 to Core_PC
//                          hangs the launch (MEASURED), so bank 0 writes none.
//       6 `enable_processor_bus`  Core_Processor_Bus = 1 for each core of
//                          `run`, after the release: a core takes control
//                          packets and uC writes only with it (MEASURED; the
//                          init CDO writes the same 1, formats/package.hpp
//                          checks it).
//   B2                    barrier rb1: every uC is done before uC 0 goes
//                          on (load and sequence: they stay on uC 0).
//
//   The barriers hold every uC of the split (none for UcSplit::uc_<g>).
//
// Each register is written once with its final value (switches) or pulsed
// (cores, DMA), so the control-packet routes of `run` are never cut: they are
// in the init CDO of every app, and `reset_switches` writes the same value.
// The `reset` kernel has no app: it writes 0 to every switch register.
//
// Locks are not reset here: the load step writes the lock values of `run`.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/kernel/context.hpp"
#include "launch/hw/regs.hpp"
#include "launch/hw/tile.hpp"

#include <array>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace launch::detail {

/// The registers that the reset part writes: array addresses, sorted, each once.
struct ResetTargets {
  std::set<uint32_t> core_ctrl; ///< stages 1, 2: Core_Control of each core tile
  std::set<uint32_t> dma_ctrl;  ///< stage 3: DMA_<dir>_<n>_Ctrl of each array DMA channel
  std::set<uint32_t> sw;        ///< stage 4: stream-switch routing registers
};

// --- Which registers -------------------------------------------------------

/// Every register of the reset part in `tile`. No shim DMA channel: the
/// runtime sequence drives them.
inline void add_tile(ResetTargets &t, const Tile &tile) {
  for (uint32_t a : tile.switch_regs())
    t.sw.insert(a);
  if (tile.kind() != Kind::shim)
    for (uint32_t a : tile.dma_ctrl_regs())
      t.dma_ctrl.insert(a);
  if (const auto core = tile.as_core())
    t.core_ctrl.insert(core->core_control());
}

/// reset, cold, chain_start: every tile of the array, from the register table.
inline ResetTargets whole_array() {
  ResetTargets t;
  for (int col = 0; col < hw::kCols; ++col)
    for (int row = 0; row <= Tile::kLastRow; ++row)
      add_tile(t, Tile(col, row));
  return t;
}

/// warm: the registers that the packages `prev` and `run` use. The init CDO
/// writes the start queue of each array DMA channel it uses, not its control
/// register; DMA_<dir>_<n>_Ctrl is the word just before
/// DMA_<dir>_<n>_Start_Queue of the same channel (hw::kDmaCtrlToQueue, checked
/// by tools/gen_hw.py).
inline ResetTargets used_by(const Package &prev, const Package &run) {
  ResetTargets t;
  for (const Package *a : {&prev, &run}) {
    for (const auto &[core, s] : a->cores)
      if (s.program)
        t.core_ctrl.insert(core.core_control());
    for_each_init(*a, [&](const TileInit &i) {
      for (const CdoWrite &q : i.start_queue)
        if (locate(q.addr).kind != Kind::shim)
          t.dma_ctrl.insert(q.addr - hw::kDmaCtrlToQueue);
      for (const auto &[addr, value] : i.sw)
        t.sw.insert(addr);
    });
  }
  return t;
}

/// Which registers the reset part of a kernel writes (`Recipe::reset`).
enum class ResetScope {
  none,        ///< no reset part
  whole_array, ///< `whole_array()`
  used_by,     ///< `used_by()` of `prev` and `run` (warm)
};

/// The registers of `scope` for the kernel `k`.
inline ResetTargets reset_targets(ResetScope scope, const KernelContext &k) {
  switch (scope) {
  case ResetScope::none: return {};
  case ResetScope::whole_array: return whole_array();
  case ResetScope::used_by:
    if (!k.prev)
      throw std::logic_error("reset_targets: used_by needs prev");
    return used_by(*k.prev, k.run);
  }
  throw std::logic_error("reset_targets: unknown scope");
}

// --- How they are written --------------------------------------------------

/// The writes of one stage: address -> value, sorted, each address once.
using RegWrites = std::map<uint32_t, uint32_t>;

/// The copies of one group: one copy per run of consecutive registers.
using Stage = std::vector<cert::DmaSyncCopy>;

/// The cores of `run` that have a program.
inline std::vector<CoreTile> run_cores(const KernelContext &k) {
  std::vector<CoreTile> out;
  for (const auto &[core, s] : k.run.cores)
    if (s.program)
      out.push_back(core);
  return out;
}

/// address -> value, to one copy per run of consecutive words. Only real
/// registers are written: a hole in the register table ends a run, so a run
/// never leaves its tile.
inline Stage contiguous_runs(const RegWrites &av) {
  Stage runs;
  for (const auto &[a, v] : av) {
    if (runs.empty() || runs.back().dst + 4 * runs.back().words.size() != a)
      runs.push_back({a, {}});
    runs.back().words.push_back(v);
  }
  return runs;
}

/// `value` at each address of `addrs`.
template <class Addrs>
inline RegWrites fill(const Addrs &addrs, uint32_t value) {
  RegWrites av;
  for (uint32_t a : addrs)
    av[a] = value;
  return av;
}

/// The writes of the stages of one group, as one sorted list. The writes of a
/// group have no order among them (one uC-DMA chain, see the top of this
/// file), so an address may be in one stage only.
inline RegWrites merge(std::initializer_list<RegWrites> stages) {
  RegWrites out;
  for (const RegWrites &st : stages)
    for (const auto &[a, v] : st)
      if (!out.emplace(a, v).second)
        throw std::logic_error(std::format("reset: two stages of one group write 0x{:08x}", a));
  return out;
}

/// Stage 1: reset the cores.
inline RegWrites reset_cores(const ResetTargets &t) { return fill(t.core_ctrl, hw::kCoreControlReset); }

/// Stage 2: release the cores (paused).
inline RegWrites disable_cores(const ResetTargets &t) { return fill(t.core_ctrl, 0x0); }

/// Stage 3a: reset the array DMA channels (Reset = 1).
inline RegWrites reset_dma(const ResetTargets &t) { return fill(t.dma_ctrl, hw::kDmaCtrlReset); }

/// Stage 3b: then all fields 0.
inline RegWrites clear_dma(const ResetTargets &t) { return fill(t.dma_ctrl, 0x0); }

/// Stage 4: each switch register gets the value of `run`, or 0. A warm kernel
/// runs just after `prev` (the contract of the chain), so a register that
/// `prev` routes to the same value is left out. (The switch writes are most of
/// the reset part. MEASURED, 3 columns: 215..349 of 551..623 registers change.)
inline RegWrites reset_switches(const KernelContext &k, const ResetTargets &t) {
  std::map<uint32_t, uint32_t> own; // the switch values of `run`, from all its tiles
  for_each_init(k.run, [&](const TileInit &i) { own.insert(i.sw.begin(), i.sw.end()); });
  std::map<uint32_t, uint32_t> before; // the switch values that `prev` wrote (warm only)
  if (k.prev)
    for_each_init(*k.prev, [&](const TileInit &i) { before.insert(i.sw.begin(), i.sw.end()); });
  RegWrites out;
  for (uint32_t a : t.sw) {
    const auto it = own.find(a);
    const uint32_t v = it == own.end() ? 0 : it->second;
    const auto was = before.find(a);
    if (was != before.end() && was->second == v)
      continue;
    out[a] = v;
  }
  return out;
}

/// Stage 5: Core_PC = kBank1PmBase (0x4000) for the cores of `run`, if `run` runs from bank 1.
inline RegWrites set_core_pc(const KernelContext &k) {
  if (!k.run_bank)
    return {};
  std::vector<uint32_t> pcs;
  for (const CoreTile &c : run_cores(k))
    pcs.push_back(c.core_pc());
  return fill(pcs, kBank1PmBase);
}

/// Stage 6: Core_Processor_Bus = 1 for the cores of `run`. It does not depend
/// on the scope: only `run` is enabled.
inline RegWrites enable_processor_bus(const KernelContext &k) {
  std::vector<uint32_t> buses;
  for (const CoreTile &c : run_cores(k))
    buses.push_back(c.core_processor_bus());
  return fill(buses, 1);
}

/// The groups of the reset part, in order (see the top of this file). Each
/// group is the sorted writes of its stages; `reset_part` cuts it into blocks.
inline std::vector<RegWrites> reset_groups(const KernelContext &k, const ResetTargets &t) {
  return {
      merge({reset_cores(t), reset_dma(t)}),                                    // G1 (then rb0)
      merge({disable_cores(t), clear_dma(t), reset_switches(k, t)}),            // G2
      merge({set_core_pc(k), enable_processor_bus(k)}),                         // G3 (then rb1)
  };
}

/// The reset part: G1, barrier rb0, G2, G3, barrier rb1 (see the top of this
/// file). It writes the routes and Core_Processor_Bus before the load part:
/// the packets transport needs them to reach a tile. Each group is cut into
/// blocks of consecutive registers (`contiguous_runs`) and split over the uCs
/// by Writers::spread (`s`); the barriers hold every uC of `s` (none for
/// UcSplit::uc_<g>). ResetScope::none writes nothing.
inline constexpr cert::UcSplit kResetSplit =
    cert::kMajorUcsOnly ? cert::UcSplit::per_column : cert::UcSplit::all;
/// The blocks of G1, G2, G3 of the kernels built so far. They depend only on
/// the scope, `prev`, `run` and its bank, so a build with many kernels makes
/// each case once (it was 1.4 ms a kernel).
using ResetCache = std::map<std::tuple<ResetScope, const Package *, const Package *, int>, std::array<Stage, 3>>;
inline void reset_part(KernelContext &k, ResetScope scope, ResetCache &cache, cert::UcSplit s = kResetSplit) {
  if (scope == ResetScope::none)
    return;
  const auto key = std::make_tuple(scope, k.prev, &k.run, k.run_bank);
  auto found = cache.find(key);
  if (found == cache.end()) {
    const std::vector<RegWrites> g = reset_groups(k, reset_targets(scope, k));
    found = cache.emplace(key, std::array<Stage, 3>{contiguous_runs(g[0]), contiguous_runs(g[1]), contiguous_runs(g[2])}).first;
  }
  const std::array<Stage, 3> &blocks = found->second;
  k.w.spread(s, blocks[0]);           // G1
  k.w.barrier(cert::Barrier::rb0, s); // B1
  k.w.spread(s, blocks[1]);           // G2
  k.w.spread(s, blocks[2]);           // G3
  k.w.barrier(cert::Barrier::rb1, s); // B2
}

} // namespace launch::detail
