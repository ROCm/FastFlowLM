//===- context.hpp - what the steps of a kernel share --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The data that the pipeline (pipeline.hpp) and the transports (transport/)
// both read. It has no behaviour of one transport.
//
//   Apps           The package of each app of the list (formats/package.hpp),
//                  with its init writes sorted by class. All kernels read them.
//   KernelContext  What the parts of ONE kernel get as their one argument: the
//                  Writer, the entry of the list and the packages of its apps
//                  (run, next, prev), found once by name when it is made.
//
// What the load step leaves for the next-PM step is a matter of the transport:
// the strategy keeps it (transport/strategy.hpp). Whether the next-PM step has
// work is a matter of the config: `has_next_pm` (the pipeline tests it).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/config.hpp"
#include "launch/formats/package.hpp"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace launch::detail {

/// Every app of the list (run, next and prev apps), by name. Read-only for the
/// steps. A `Package` holds values only (its init writes are sorted by class
/// when it is loaded, formats/package.hpp), so the map can copy or move it.
using Apps = std::map<std::string, Package>;

/// The one argument of every step of one kernel (a parameter object).
///
/// The steps get the packages, not `Apps`: each app of the entry is found by
/// name here, one time. `next` and `prev` are null when the entry has no such
/// app (`next`: cold; `prev`: cold, chain_start). A step tests the pointer, not
/// the `Config`, to know if the app is there; for its bank it reads
/// `run_bank` or `next_bank`.
struct KernelContext {
  cert::Writers &w; ///< one Writer per uC; the reset spreads over uCs by tile (cert::UcSplit, reset.hpp); the other steps use UcSplit::uc_0 (uC 0)
  const Config &c;
  const Package &run;            ///< the package of `c.run().app`; an empty package for `reset`
  const Package *next = nullptr; ///< the package of `c.next()->app` (chain_start, warm with next)
  const Package *prev = nullptr; ///< the package of the previous app (warm)
  const int run_bank;            ///< the PM bank of `run` (0 for reset)
  const int next_bank;           ///< the PM bank of `next` (0 when there is no `next`)
  const bool load_pm;            ///< the load part writes the PM of the app (`Recipe::load_pm`, pipeline.hpp)

  KernelContext(cert::Writers &w, const Apps &apps, const Config &c, bool load_pm)
      : w(w), c(c), run(c.kind() == Config::Kind::reset ? no_app() : find(apps, c, c.run().app)),
        next(c.next() ? &find(apps, c, c.next()->app) : nullptr), prev(prev_of(apps, c)), run_bank(c.run().bank),
        next_bank(c.next() ? c.next()->bank : 0), load_pm(load_pm) {}

  /// The next app has a PM image in its bank: the next_pm part has work.
  bool has_next_pm() const {
    if (!next)
      return false;
    for (const auto &[tile, core] : next->cores)
      for (const Image &im : core.bank[next_bank])
        if (im.pm)
          return true;
    return false;
  }

  /// Stop with an error that names the entry.
  [[noreturn]] void fail(const std::string &m) const { fail(c, m); }

private:
  /// The `run` of a kernel without an app (`reset`): no cores, no writes.
  static const Package &no_app() {
    static const Package empty;
    return empty;
  }

  [[noreturn]] static void fail(const Config &c, const std::string &m) {
    throw std::runtime_error("configuration '" + c.name + "': " + m);
  }

  static const Package &find(const Apps &apps, const Config &c, const std::string &app) {
    const auto it = apps.find(app);
    if (it == apps.end())
      fail(c, "the package of app '" + app + "' is not loaded");
    return it->second;
  }

  static const Package *prev_of(const Apps &apps, const Config &c) {
    const auto *w = std::get_if<Config::Warm>(&c.spec);
    return w ? &find(apps, c, w->prev) : nullptr;
  }
};

} // namespace launch::detail
