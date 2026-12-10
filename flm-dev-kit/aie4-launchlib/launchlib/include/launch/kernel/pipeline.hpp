//===- pipeline.hpp - the parts of one launch kernel --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// A kernel is made of the same parts, always in the same order. The kind of the
// kernel only says which parts it has: its `Recipe`, one row of this table.
//
//   kind         reset        load  load_pm  next_pm  sequence
//   reset        whole_array
//   cold         whole_array  x     x                 x
//   chain_start  whole_array  x     x        x        x
//   warm         used_by      x              x        x
//   rerun                                             x
//
// `KernelPipeline::build_kernel` runs the parts of the recipe in this order.
// The reset and sequence parts are the same for every transport; the other
// parts are functions of the `TransportStrategy` (transport/strategy.hpp):
//
//   reset     reset the cores, disable the cores, reset  reset.hpp `reset_part`
//             the DMA channels, reset the switches. The
//             scope gives the registers (reset.hpp
//             `reset_targets`). used_by (warm): those of
//             `prev` and `run`.
//   load      load the app: BDs, locks, DM, and PM if    load
//             load_pm; then start it: the DMA channels,
//             then the cores
//   next_pm   write the PM of the next app now, and      write_next_pm,
//             wait for it after the sequence. Skipped    wait_next_pm
//             if there is no next app (a warm kernel
//             without next) or it has no PM
//             (KernelContext::has_next_pm)
//   sequence  the runtime sequence of the host: shim     `run_sequence`
//             BDs and waits
//
// warm has no load_pm: the next_pm part of the kernel before (chain_start or
// warm) put its PM in place. rerun runs the app that the kernel before left in
// the array again: only its runtime sequence.
//
// A new kind is a new row of `recipe`. A new transport is a new
// `TransportStrategy` (transport/strategy.hpp).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/config.hpp"
#include "launch/kernel/context.hpp"
#include "launch/kernel/reset.hpp"
#include "launch/rt/rt.hpp"
#include "launch/transport/strategy.hpp"

#include <set>
#include <stdexcept>

namespace launch::detail {

/// Which parts a kernel has.
struct Recipe {
  ResetScope reset; ///< which registers the reset part writes; none: no reset
  bool load;        ///< load the app and start it
  bool load_pm;     ///< the load part writes the PM of the app too (KernelContext::load_pm)
  bool next_pm;     ///< write the PM of the next app, and wait for it
  bool sequence;    ///< the runtime sequence of the host
};

/// The recipe of each kind (the table above), without a check.
inline Recipe recipe_row(Config::Kind kind) {
  using K = Config::Kind;
  using S = ResetScope;
  switch (kind) {
  //                                reset           load   load_pm next_pm sequence
  case K::reset:           return {S::whole_array, false, false, false, false};
  case K::cold:            return {S::whole_array, true,  true,  false, true};
  case K::chain_start:     return {S::whole_array, true,  true,  true,  true};
  case K::warm:            return {S::used_by,     true,  false, true,  true};
  case K::rerun:           return {S::none,        false, false, false, true};
  }
  throw std::logic_error("recipe: unknown kind");
}

/// The recipe of a kind. next_pm needs load: a strategy may keep state from
/// `load` for `write_next_pm`. load_pm is a part of load.
inline Recipe recipe(Config::Kind kind) {
  const Recipe r = recipe_row(kind);
  if (r.next_pm && !r.load)
    throw std::logic_error("recipe: next_pm needs load");
  if (r.load_pm && !r.load)
    throw std::logic_error("recipe: load_pm needs load");
  return r;
}

/// The result of one kernel.
struct KernelBuild {
  cert::ProgramSet program;
  std::set<unsigned> args; ///< the kernel arguments that the runtime sequence uses
};

/// Builds the program of each kernel (Template Method). The parts that depend
/// on the transport go to `transport_` (Strategy).
class KernelPipeline {
public:
  KernelPipeline(const Apps &apps, TransportStrategy &transport, const SequenceMap &seqs)
      : apps_(apps), transport_(transport), seqs_(seqs) {}

  /// Build the program of one kernel. The kernel argument of the packet
  /// buffer is not counted here (launch.hpp `build` adds it).
  KernelBuild build_kernel(const Config &c) const {
    cert::Writers w(c.name);
    const Recipe r = recipe(c.kind());
    KernelContext k(w, apps_, c, r.load_pm);
    const bool next_pm = r.next_pm && k.has_next_pm();
    KernelBuild out;

    reset_part(k, r.reset, reset_cache_);
    if (r.load)
      transport_.load(k);
    if (next_pm)
      transport_.write_next_pm(k);
    if (r.sequence)
      run_sequence(k, out);
    if (next_pm)
      transport_.wait_next_pm(k);
    // Windows: every kernel has code on the same uCs. After 3+ reruns (code on
    // uC 0 only) in a row, a later run's job never reached uCs 2 and 4: uC 0
    // hung at its first barrier (2026-11-09, vadd_vmul_bf16 mix3, "aaaam" x10).
    if (cert::kMajorUcsOnly && c.kind() == Config::Kind::rerun)
      w.barrier(cert::Barrier::rb0, cert::UcSplit::per_column);

    out.program = w.finish();
    return out;
  }

private:
  /// Write the runtime sequence `c.sequence_key()` (default: the run app).
  /// Puts the kernel arguments that it uses in `out`.
  void run_sequence(KernelContext &k, KernelBuild &out) const {
    const Config &c = k.c;
    const std::string key = c.sequence_key();
    const auto seq = seqs_.find(key);
    if (seq == seqs_.end())
      throw std::invalid_argument("configuration '" + c.name + "': no runtime sequence '" + key + "' for app '" +
                                  c.run().app + "'");
    Rt rt(k.w, k.run);
    try {
      seq->second(rt);
    } catch (const std::exception &e) {
      throw std::runtime_error("configuration '" + c.name + "': runtime sequence '" + key + "': " + e.what());
    }
    out.args = rt.args();
  }

  const Apps &apps_;
  TransportStrategy &transport_;
  const SequenceMap &seqs_;
  mutable ResetCache reset_cache_; ///< reset.hpp: the reset blocks of the kernels built so far
};

} // namespace launch::detail
