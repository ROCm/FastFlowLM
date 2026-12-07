//===- concat.hpp - concatenate ProgramSets into one kernel -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Concatenates several already-built ProgramSets so they execute back-to-back
// inside one CERT kernel launch, eliminating per-run firmware handoff between
// steps.
//
// For each step i > 0:
//   * If the union of uCs used by step i - 1 and step i has more than one uC,
//     insert REMOTE_BARRIER $rb4 across that mask so every uC of step i - 1
//     finishes (including uC 0's sequence and next-PM wait) before any uC of
//     step i begins.
//   * Copy every bundle of every uC into the output with cert::append (which
//     re-packs into <= 8192 B pages), remapping each DesSync BD's `patch_arg`
//     through `step.arg_map` when non-empty.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/program.hpp"
#include "launch/cert/writer.hpp"

#include <bit>
#include <cstdint>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cert {

/// One step of `concat`: a built ProgramSet and an optional kernel-argument
/// remap (`local arg -> fused kernel arg`). Empty `arg_map` keeps all indices.
struct ConcatStep {
  const ProgramSet *prog = nullptr;
  std::vector<unsigned> arg_map;
};

namespace detail {

inline Bundle remap_bundle(const Bundle &src, const std::vector<unsigned> &arg_map) {
  if (arg_map.empty())
    return src;
  Bundle dst = src;
  for (Op &op : dst.ops)
    if (auto *des = std::get_if<DesSync>(&op))
      for (UcDmaBd &bd : des->bds)
        if (bd.patch_arg) {
          if (*bd.patch_arg >= arg_map.size())
            throw std::out_of_range(
                std::format("cert::concat: patch_arg {} past arg_map size {}", *bd.patch_arg, arg_map.size()));
          bd.patch_arg = arg_map[*bd.patch_arg];
        }
  return dst;
}

} // namespace detail

/// Concatenate `steps` into one ProgramSet named `name`.
inline ProgramSet concat(const std::string &name, std::span<const ConcatStep> steps) {
  if (name.empty())
    throw std::invalid_argument("cert::concat: empty kernel name");
  if (steps.empty())
    throw std::invalid_argument("cert::concat: empty step list");

  ProgramSet out;
  for (unsigned g = 0; g < kUcCount; ++g)
    out.uc[g].name = g == 0 ? name : std::format("g{}_{}", g, name);

  uint32_t prev_ucs = 0;
  for (size_t i = 0; i < steps.size(); ++i) {
    if (!steps[i].prog)
      throw std::invalid_argument(std::format("cert::concat '{}': step {} has null program", name, i));
    const ProgramSet &src = *steps[i].prog;
    const uint32_t cur_ucs = src.used_ucs();
    if (i > 0) {
      const uint32_t mask = prev_ucs | cur_ucs;
      if (std::popcount(mask) >= 2)
        for (unsigned g = 0; g < kUcCount; ++g)
          if (mask >> g & 1)
            append(out.uc[g].jobs, Bundle{{Op{RemoteBarrier{static_cast<uint32_t>(Barrier::rb4), mask}}}});
    }
    for (unsigned g = 0; g < kUcCount; ++g)
      for (const Job &job : src.uc[g].jobs)
        for (const Bundle &b : job.bundles)
          append(out.uc[g].jobs, detail::remap_bundle(b, steps[i].arg_map));
    prev_ucs = cur_ucs;
  }
  return out;
}

} // namespace cert
