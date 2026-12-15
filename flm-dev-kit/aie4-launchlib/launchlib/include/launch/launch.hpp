//===- launch.hpp - build one ELF of launch kernels ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The one call of the library:
//
//     launch::Result r = launch::build(launch::config_from_json(text), sequences);
//     // list:      a launch::ConfigList (config.hpp), from JSON or filled in C++
//     // sequences: a launch::SequenceMap (rt.hpp): app name -> its runtime sequence.
//                   The library has none. They are the host program's (host_test/sequence.hpp).
//
// `build()` reads the built files of every app of the list (formats/package.hpp) and writes
// ONE ELF with one kernel for each entry of the list. The result has the ELF
// (bytes), the packet buffer (bytes, kernel argument Result::packet_arg, packets transport only)
// and the kernel names. Nothing is written to a file and no tool is run.
//
// A reset, cold or chain_start kernel resets the whole array, so it can follow
// any kernel; cold and chain_start then load their app. A warm kernel resets
// only what `prev` and its own app use, so the host must launch it right after
// a kernel of `prev`. A rerun kernel runs only the runtime sequence of the
// app that is in the array. The design is:
//
//   kernel/pipeline.hpp  `KernelPipeline::build_kernel`: the parts of a kernel, in a
//                        fixed order; `recipe` (a table) says which parts each kind has
//   kernel/reset.hpp     the reset part; `ResetScope` says which registers
//   transport/  Strategy the parts that depend on the transport (config.hpp `Transport`)
//     strategy.hpp                         the interface: TransportStrategy (one build)
//     ucdma_strategy.hpp                   the uC copies images and BDs with uC-DMA chains
//     packets_strategy.hpp                 control packets from the host buffer, with a barrier
//
// `make_transport()` below is the one place that names the concrete transports.
// `build()` only loads and analyses the packages, runs the pipeline once for each
// entry of the list, and writes the ELF.
//
// The kernel count, the facts that were measured, and the tests are in README.md.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/cert/elf.hpp"
#include "launch/config.hpp"
#include "launch/kernel/context.hpp"
#include "launch/formats/package.hpp"
#include "launch/kernel/pipeline.hpp"
#include "launch/rt/rt.hpp"
#include "launch/transport/packets_strategy.hpp"
#include "launch/transport/ucdma_strategy.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace launch {

/// The instructions of one kernel (for reports and tests).
struct KernelStats {
  std::string name;
  size_t jobs = 0, write32 = 0, maskwrite32 = 0, ucdma = 0, patches = 0, waits = 0;
  size_t barriers = 0; ///< REMOTE_BARRIER ops (all uCs)
  size_t read32 = 0;   ///< READ_32 ops; write32 also counts WRITE_32_D
  size_t polls = 0;    ///< MASK_POLL_32 ops
  /// uCs with a job: XRT gives a run one 24 B ert_dpu_data per such uC. After
  /// fill_idle, a rerun kernel has as many uCs as the ELF.
  unsigned ucs = 0;
};

struct Result {
  std::vector<char> elf;                 ///< the ELF file
  std::vector<char> packets;             ///< the packet buffer (packets transport; empty for ucdma)
  std::optional<unsigned> packet_arg;    ///< its kernel argument (packets transport; nothing for ucdma)
  std::vector<std::string> kernel_names; ///< `main:<name>`, in the order of the list
  std::vector<KernelStats> stats;        ///< in the order of the list
  unsigned arg_count = 0;                ///< kernel arguments: the largest used (sequences, packet_arg) + 1
  double build_ms = 0;
};

namespace detail {

/// The one place that knows the transports (a factory).
/// `packet_arg`: the kernel argument of the packet buffer (packets only).
inline std::unique_ptr<TransportStrategy> make_transport(Transport t, unsigned packet_arg) {
  switch (t) {
  case Transport::packets: return std::make_unique<PacketsStrategy>(packet_arg);
  case Transport::ucdma: return std::make_unique<UcdmaStrategy>();
  }
  throw std::invalid_argument("unknown transport");
}

/// The ops of all the uCs of a kernel together.
inline KernelStats count_ops(const std::string &name, const cert::ProgramSet &s) {
  KernelStats k;
  k.name = name;
  for (const cert::Program &p : s.uc) {
    k.jobs += p.jobs.size();
    k.ucs += p.jobs.empty() ? 0 : 1;
    for (const cert::Job &j : p.jobs)
      for (const cert::Bundle &b : j.bundles)
        for (const cert::Op &op : b.ops)
          std::visit(cert::Overload{
                         [&](const cert::Write32 &) { ++k.write32; },
                         [&](const cert::MaskWrite32 &) { ++k.maskwrite32; },
                         [&](const cert::DesSync &d) {
                           ++k.ucdma;
                           for (const cert::UcDmaBd &bd : d.bds)
                             k.patches += bd.patch_arg ? 1 : 0;
                         },
                         [&](const cert::WaitTcts &) { ++k.waits; },
                         [&](const cert::RemoteBarrier &) { ++k.barriers; },
                         [&](const cert::Read32 &) { ++k.read32; },
                         [&](const cert::Write32D &) { ++k.write32; },
                         [&](const cert::MaskPoll32 &) { ++k.polls; },
                         [&](const cert::Nop &) {},
                     },
                     op);
  }
  return k;
}

} // namespace detail

/// Intermediate result of `build_programs()`, before `fill_idle` and ELF emission.
/// Passes (such as `launch::fuse` in fuse.hpp) can transform this before `finish()`.
struct BuiltPrograms {
  std::vector<cert::NamedProgram> instances;
  std::vector<std::set<unsigned>> args; ///< runtime kernel arguments of each instance
  std::vector<char> packets;            ///< packet buffer (packets transport; empty for ucdma)
  std::optional<unsigned> packet_arg;   ///< reserved kernel argument for packets (packets transport)
  double build_ms = 0;
};

/// Stage 1: load packages and build each kernel's CERT ProgramSet.
inline BuiltPrograms build_programs(const ConfigList &list, const SequenceMap &seqs) {
  using namespace detail;
  const auto t0 = std::chrono::steady_clock::now();
  validate(list);

  // Read the package of every app of the list (run, next, prev) one time. The
  // loader also sorts and checks the init CDO.
  Apps apps;
  for (const Config &c : list.configs)
    for (const std::string &app : c.apps())
      if (!apps.count(app)) {
        Package p;
        try {
          p = load_package(list.package_dir, app);
        } catch (const std::exception &e) {
          throw std::runtime_error("configuration '" + c.name + "': " + e.what());
        }
        apps.emplace(app, std::move(p));
      }

  // The same pipeline for every kernel; the transport is the strategy.
  const std::unique_ptr<TransportStrategy> transport = make_transport(list.transport, list.packet_arg);
  const KernelPipeline pipeline(apps, *transport, seqs);

  BuiltPrograms out;
  const std::optional<unsigned> reserved = transport->reserved_arg();
  out.instances.reserve(list.configs.size());
  out.args.reserve(list.configs.size());
  for (const Config &c : list.configs) {
    KernelBuild b = pipeline.build_kernel(c);
    if (reserved && b.args.count(*reserved))
      throw std::invalid_argument("configuration '" + c.name + "': its runtime sequence uses kernel argument " +
                                  std::to_string(*reserved) + ", the packet buffer (packet_arg)");
    out.instances.push_back({c.name, std::move(b.program)});
    out.args.push_back(std::move(b.args));
  }
  if (auto pb = transport->packet_buffer()) {
    out.packets = std::move(*pb);
    out.packet_arg = reserved;
  }
  out.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

/// Stage 2: run `fill_idle`, compute stats, and write the ELF.
/// `load_segments = false`: an ELF that XRT parses much faster (see elf.hpp).
inline Result finish(BuiltPrograms built, bool fill_idle_ucs = true, bool load_segments = true) {
  using namespace detail;
  const auto t0 = std::chrono::steady_clock::now();
  Result res;
  for (const cert::NamedProgram &np : built.instances)
    res.kernel_names.push_back("main:" + np.name);
  for (const std::set<unsigned> &a : built.args)
    if (!a.empty())
      res.arg_count = std::max(res.arg_count, *a.rbegin() + 1); // largest + 1: gaps are arguments too
  // Before the stats: they count the uCs that fill_idle adds.
  if (fill_idle_ucs)
    cert::fill_idle(built.instances);
  for (const cert::NamedProgram &np : built.instances)
    res.stats.push_back(count_ops(np.name, np.prog));
  if (built.packet_arg)
    res.arg_count = std::max(res.arg_count, *built.packet_arg + 1);
  res.packets = std::move(built.packets);
  res.packet_arg = built.packet_arg;
  res.elf = cert::write_elf(built.instances, res.arg_count, "main", load_segments);
  res.build_ms = built.build_ms +
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

/// Build the ELF of a list, with the runtime sequences of `seqs`. Throws
/// std::invalid_argument for a wrong list and std::runtime_error for a wrong
/// package or sequence. The error names the entry or the file.
inline Result build(const ConfigList &list, const SequenceMap &seqs) {
  return finish(build_programs(list, seqs), list.fill_idle_ucs);
}

} // namespace launch
