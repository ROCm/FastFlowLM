//===- fuse.hpp - fuse built kernels into one CERT launch -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Optional pass between `launch::build_programs()` and `launch::finish()`:
//
//   auto built = launch::build_programs(list, seqs);
//   auto fused = launch::fuse(built, groups);
//   auto res   = launch::finish(std::move(fused), list.fill_idle_ucs);
//
// Each `FuseGroup` concatenates the built programs of its steps via
// `cert::concat`, remapping each step's kernel argument indices through
// `arg_map` and preserving the shared packet buffer.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/concat.hpp"
#include "launch/launch.hpp"

#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace launch {

/// One step of a fused kernel: index into `BuiltPrograms::instances` and
/// optional kernel-argument remap (`local arg -> fused kernel arg`).
struct FuseStep {
  size_t program = 0;
  std::vector<unsigned> arg_map;
};

/// One output kernel formed by concatenating `steps` into a single CERT launch.
struct FuseGroup {
  std::string name;
  std::vector<FuseStep> steps;
};

/// Concatenate `groups` from `built` into a new `BuiltPrograms` ready for
/// `launch::finish()`.
inline BuiltPrograms fuse(const BuiltPrograms &built, std::span<const FuseGroup> groups) {
  if (groups.empty())
    throw std::invalid_argument("fuse: empty group list");
  BuiltPrograms out;
  out.packets = built.packets;
  out.packet_arg = built.packet_arg;
  out.build_ms = built.build_ms;
  out.instances.reserve(groups.size());
  out.args.reserve(groups.size());

  std::set<std::string> names;
  for (const FuseGroup &g : groups) {
    if (g.name.empty())
      throw std::invalid_argument("fuse: group has no name");
    if (!names.insert(g.name).second)
      throw std::invalid_argument("fuse: two groups are named '" + g.name + "'");
    if (g.steps.empty())
      throw std::invalid_argument("fuse: group '" + g.name + "' has no steps");
    std::vector<cert::ConcatStep> csteps;
    csteps.reserve(g.steps.size());
    std::set<unsigned> args;
    for (const FuseStep &s : g.steps) {
      if (s.program >= built.instances.size())
        throw std::out_of_range("fuse: group '" + g.name + "': program index out of range");
      for (const unsigned a : built.args[s.program]) {
        const unsigned mapped = s.arg_map.empty() ? a : s.arg_map.at(a);
        if (built.packet_arg && mapped == *built.packet_arg)
          throw std::invalid_argument("fuse: group '" + g.name + "': remaps a runtime argument onto packet_arg " +
                                      std::to_string(*built.packet_arg));
        args.insert(mapped);
      }
      csteps.push_back({&built.instances[s.program].prog, s.arg_map});
    }
    out.instances.push_back({g.name, cert::concat(g.name, csteps)});
    out.args.push_back(std::move(args));
  }
  return out;
}

} // namespace launch
