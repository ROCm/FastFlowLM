//===- npu_utils.hpp - apps and runlists on the NPU's two PM banks -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The program model: create apps, add them to runlists, build once.
//
//   npu_utils::npu_app_manager npu(device, "images/qwen3_6_moe");   // the package directory
//   // an op's metadata: its shapes and buffers (buffer 0 is the call's first BO, 1 its second ...)
//   npu_utils::npu_app norm = npu.create_app(std::make_unique<rms_add::metadata>(L, x, r, w, out));
//   npu_utils::npu_app qkv = npu.create_app(std::make_unique<mvm::metadata>(K, x, segments));
//   npu_utils::npu_runlist &layer = npu.runlist("layer");
//   layer.add(norm, {activations});
//   layer.add(qkv, {activations, weights});
//   npu.build();                                // one ELF, the hw_context, every run
//   layer.run_ms();                             // or execute() ... wait()
//
// An app is an op's metadata object (npu_sequence.hpp's npu_metadata): the
// array program of the package it runs on (a design: the cores' code and the
// array's configuration for both PM banks), and its kernel's seq_gen, which
// writes the runtime sequence from the metadata at build(). Every app owns the whole array while it runs. build()
// turns each call of a runlist into a kernel: the first resets the array and
// loads its program (~36 us on 3 x 4 cores); each later one switches programs
// through the cores' two program-memory banks, the program of the call already
// written into its bank by the call before it while that one ran (~13.5 us),
// and writes the next different program into the other bank unless it is
// there already. A program stays in its bank while it is not overwritten: in
// A B C D C C D the last C and D load no program memory. Several apps can run
// on one program; a call right after a call of the same program runs only its
// sequence when both apps allow it (npu_metadata::rerun), else it resets and
// reloads the state on that bank. Equal kernels are made once. A runlist can
// run again and again, and runlists in any order: each starts from a reset array.
//
// Calls known only at run time (count, buffers: a batched MoE's expert jobs)
// go in the npu_dynamic_list, on apps made with create_dynamic_app: each such
// call resets the array and loads its program itself, so they come in any
// order; the list is filled, run and cleared again per use.
//
// A pass whose calls are known only at run time but come again (the vision tower of a crop layout) goes in an
// npu_plan: built runlists and calls of dynamic apps put together once, after build(), into ONE submit that is kept
// and run again and again. A dynamic call right after one of the same program runs only its sequence (rerun).
//
// Everything is declared before build(): a new app or runlist afterwards needs
// a new manager. Implemented on the launch library (aie4-launchlib/launchlib/include/launch), which
// nothing above this layer names.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/npu_sequence.hpp"
#include "npu_utils/aie4/submit_log.hpp"

#include "launch/fuse.hpp"
#include "launch/launch.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#ifdef _WIN32
#include <xrt/experimental/xrt_ini.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace npu_utils {

/// One kernel's control code after build(): name, jobs, writes, waits ...
using kernel_report = launch::KernelStats;

class npu_app_manager;

/// An app of a manager: an op's metadata, its program and sequence (npu_app_manager::create_app).
class npu_app {
public:
  npu_app() = default;
  const std::string &name() const;
  bool valid() const { return manager_ != nullptr; }

private:
  friend class npu_app_manager;
  friend class npu_runlist;
  friend class npu_dynamic_list;
  friend class npu_plan;
  npu_app(const npu_app_manager *manager, size_t index) : manager_(manager), index_(index) {}
  const npu_app_manager *manager_ = nullptr;
  size_t index_ = 0;
};

/// An ordered list of calls, run as one xrt::runlist (or a few in order, when
/// it is longer than the driver takes in one).
class npu_runlist {
public:
  /// Append a call of `app` on `buffers` (its sequence's buffers 0, 1, ...). Before build() only.
  void add(const npu_app &app, std::vector<xrt::bo> buffers);

  void execute();
  void wait();
  /// execute() + wait(), in ms.
  double run_ms() {
    const auto start = std::chrono::steady_clock::now();
    execute();
    wait();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }
  /// Fuse up to `max_calls` consecutive calls (using at most `max_buffers` distinct
  /// BOs) into one CERT kernel launch via `launch::FuseGroup`. Default 1: disabled.
  void set_chain_group(size_t max_calls, size_t max_buffers = 64) {
    if (max_calls == 0)
      throw std::invalid_argument("npu_utils: chain group size must be >= 1");
    chain_group_ = max_calls;
    chain_max_buffers_ = max_buffers;
  }

  size_t size() const { return calls_.size(); }
  size_t run_count() const { return runs_.size(); }
  const std::string &name() const { return name_; }

private:
  friend class npu_app_manager;
  friend class npu_plan;
  struct call {
    size_t app;
    std::vector<xrt::bo> buffers;
  };
  struct grouped_run {
    size_t kernel = 0;
    std::vector<xrt::bo> buffers;
    bool restart = false; // the kernel resets the array: it needs nothing of the run before it
  };
  npu_runlist(npu_app_manager &manager, std::string name) : manager_(manager), name_(std::move(name)) {}

  npu_app_manager &manager_;
  std::string name_;
  size_t chain_group_ = 1;
  size_t chain_max_buffers_ = 64;
  std::vector<call> calls_;
  std::vector<grouped_run> grouped_runs_;
  std::deque<xrt::run> runs_; // an xrt::runlist keeps references: never reallocate
  std::vector<xrt::runlist> lists_;
};

/// No limit: XRT cuts a runlist into chains of 24 runs itself. On Windows the
/// launch library uses 3 uCs (cert::kMajorUcsOnly), so a chain of 24 fits the driver.
inline constexpr size_t default_max_runs = 1u << 20;

/// A warm call at the 9th run of one of XRT's 24-run chains (call 24k + 8 of a submit
/// from an empty queue) hangs at random after the NPU was idle (uC 0 in wait_tcts on a
/// shim's answer; the array state of the call before is gone). build() makes those calls
/// chain_starts. Windows, measured 2026-11-09/10 (internal notes):
/// vadd_vmul_bf16 mix3 hangs at call 32 (most) and 104; qwen3.6 decode (161 calls, a
/// chain_start every 32nd) still hung in a chain headed at 48, 72 or 144. Linux the same
/// (2026-11-13): mix3 --cut 0 with 50 ms idle hung 8/8 seeds at calls 32, 56, 80, 104;
/// qwen3.5-2B in p128's call 32 after the vision tower (1 in ~580 tower + p128 loops).
inline constexpr size_t xrt_chain_runs = 24, chain_hang_run = 8;

namespace detail {
/// Windows: XRT's MCDM residency controller evicts the BOs of every command not run since the last OS
/// trim. After ~8 s of NPU idle (two trims with no submit) that is every BO of the engine (qwen3.6: 126
/// BOs, 20.2 GB), and the next large submit (a decode runlist) IOMMU-faults on the NPU: uC 0 in wait_tcts
/// on a shim's answer, ERT_CMD_STATE_TIMEOUT (2026-12-05, internal notes finding F).
/// flm.exe (FastFlowLM #1221) and corelib turn it off; this does it for every program that loads an
/// engine. Set at load, before the process opens a device: XRT reads the key once, after that set()
/// throws. It also throws when flm.exe set the key already, so the result is only reported (FLM_NPU_LOG).
#ifdef _WIN32
inline const bool residency_controller_off = [] {
  try {
    xrt::ini::set("Runtime.disable_residency_controller", "true");
    return true;
  } catch (...) {
    return false; // the key was read already: set by flm.exe, or the process opened a device first
  }
}();
#else
inline const bool residency_controller_off = true; // Linux has no residency controller
#endif
} // namespace detail

/// Calls made at run time, each on an app of create_dynamic_app (run as one
/// xrt::runlist, or a few in order, like npu_runlist).
class npu_dynamic_list {
public:
  struct call_spec {
    npu_app app;
    const xrt::bo *const *buffers = nullptr;
    size_t count = 0;
  };

  /// Drop the calls of the last use (after wait()).
  void clear() {
    for (; waited_ < started_; ++waited_)
      lists_[waited_].wait();
    for (size_t i = 0; i < list_count_; ++i)
      lists_[i].reset();
    list_count_ = in_last_ = started_ = waited_ = 0;
    std::fill(used_.begin(), used_.end(), 0);
  }
  /// Append a call of `app` (a dynamic app) on `buffers`. After build() only.
  void add(const npu_app &app, std::span<const xrt::bo> buffers);
  void add(const npu_app &app, const std::vector<xrt::bo> &buffers) { add(app, std::span<const xrt::bo>(buffers)); }
  void add_ptrs(const npu_app &app, const xrt::bo *const *buffers, size_t count);
  /// Bind `batch` and append in order.
  void add_batch(std::span<const call_spec> batch);
  /// Start the calls added since the last start; the host can add more while they run (a new xrt::runlist).
  void start_part();
  /// The calls added and not yet started.
  size_t pending() const { return list_count_ > started_ ? in_last_ : 0; }
  /// Start the calls not yet started.
  void execute();
  void wait() {
    try {
      for (; waited_ < list_count_; ++waited_)
        lists_[waited_].wait();
    } catch (const std::exception &e) {
      detail::submit_log::get().fail("dynamic", e.what());
      throw;
    }
    detail::submit_log::get().done("dynamic");
  }

private:
  friend class npu_app_manager;
  struct cached_run {
    xrt::run run;
    std::vector<xrt::bo> bound;
  };
  explicit npu_dynamic_list(npu_app_manager &manager) : manager_(manager) {}
  cached_run &take_run(const npu_app &app);
  static void bind_changed(cached_run &entry, const xrt::bo *const *buffers, size_t count);
  void push_run(xrt::run &run);

  npu_app_manager &manager_;
  std::deque<xrt::runlist> lists_;
  size_t list_count_ = 0;           // active lists in this use
  size_t in_last_ = 0;              // runs in lists_[list_count_ - 1]
  size_t started_ = 0, waited_ = 0; // lists executed, lists waited for
  std::vector<size_t> used_;                 // [app]: runs taken this use
  std::vector<std::deque<cached_run>> runs_; // [app]: made on first need, kept
};

/// Calls put together after build() and kept: whole built runlists and calls of dynamic apps, in order, as one
/// submit (or a few in order, like npu_runlist). Fill it once for a set of calls, then run it again and again: a run
/// costs no host work. clear() empties it for another set of calls; the xrt::run objects are kept and used again
/// (making one costs ~80 us, binding its buffers ~10 us). A dynamic call right after a dynamic call of the same
/// program runs only its sequence when both apps were made with `plan_rerun`; else it resets the array and loads its
/// program.
/// Every run that is first in a submit or run 8 of one of XRT's 24-run chains must reset the array (chain_hang_run):
/// a dynamic call does it there; a run of a built runlist must be one that resets (a runlist's first run; fuse a
/// runlist into one run with set_chain_group), else add() throws.
class npu_plan {
public:
  explicit npu_plan(npu_app_manager &manager) : manager_(manager) {}
  npu_plan(const npu_plan &) = delete;
  npu_plan &operator=(const npu_plan &) = delete;

  /// Append every run of the built `runlist`.
  void add(const npu_runlist &runlist);
  /// Append a call of `app` (a dynamic app) on `buffers`.
  void add(const npu_app &app, std::span<const xrt::bo> buffers);
  void add(const npu_app &app, const std::vector<xrt::bo> &buffers) { add(app, std::span<const xrt::bo>(buffers)); }
  /// Drop the calls (not while it runs).
  void clear() {
    for (size_t i = 0; i < list_count_; ++i)
      lists_[i].reset();
    list_count_ = in_last_ = run_count_ = 0;
    std::fill(used_.begin(), used_.end(), 0);
    rerun_program_.clear();
  }

  void execute() {
    if (list_count_ == 0)
      throw std::logic_error("npu_utils: empty plan");
    detail::submit_log::get().execute("plan", run_count_);
    // several lists run in order: each waits for the one before it
    for (size_t index = 0; index + 1 < list_count_; ++index) {
      lists_[index].execute();
      lists_[index].wait();
    }
    lists_[list_count_ - 1].execute();
  }
  void wait() {
    try {
      lists_[list_count_ - 1].wait();
    } catch (const std::exception &e) {
      detail::submit_log::get().fail("plan", e.what());
      throw;
    }
    detail::submit_log::get().done("plan");
  }
  size_t run_count() const { return run_count_; }

private:
  /// The place of the next run: a new list when the last one is full. True: the run there must reset the array.
  bool next_place();
  /// A run of kernel `kernel` (a kept one, or a new one), appended to the last list.
  xrt::run &append(size_t kernel);

  npu_app_manager &manager_;
  std::deque<xrt::runlist> lists_;
  size_t list_count_ = 0;     // lists of the calls now
  size_t in_last_ = 0;        // runs in lists_[list_count_ - 1]
  size_t run_count_ = 0;
  std::vector<std::deque<xrt::run>> runs_; // [kernel]: made on first need, kept (an xrt::runlist keeps references)
  std::vector<size_t> used_;               // [kernel]: runs taken by the calls now
  std::string rerun_program_;              // the program of the last run when a rerun may follow it, else empty
};

class npu_app_manager {
public:
  /// `package_dir`: the apps' array programs (one folder each). `max_runs`: the
  /// most runs one xrt::runlist takes; a longer npu_runlist becomes several. `fill_idle_ucs`: every kernel gives work
  /// to every uC that any kernel uses (launch::ConfigList::fill_idle_ucs; +1 to +3 us for a call that used fewer
  /// uCs). Keep it true: a uC with no work in a call of a runlist can end in ERT_CMD_STATE_TIMEOUT (STEP 7e).
  npu_app_manager(xrt::device &device, std::string package_dir, size_t max_runs = default_max_runs,
                  bool fill_idle_ucs = true)
      : device_(device), package_dir_(std::move(package_dir)), max_runs_(max_runs), fill_idle_ucs_(fill_idle_ucs) {
    // odr-use keeps the load-time initializer in every engine library
    if (std::getenv("FLM_NPU_LOG"))
      std::fprintf(stderr, "[npu_utils] XRT residency controller: %s\n",
                   detail::residency_controller_off ? "disabled at load"
                                                    : "key read before load (set by the host, e.g. flm.exe)");
  }
  npu_app_manager(const npu_app_manager &) = delete;
  npu_app_manager &operator=(const npu_app_manager &) = delete;

  /// A new app of op metadata `meta` (the manager keeps it: seq_gen reads it at build()).
  npu_app create_app(std::unique_ptr<npu_metadata> meta) { return add_app(std::move(meta), false); }
  /// A new app for npu_dynamic_list and npu_plan calls. `plan_rerun` (the metadata sets rerun): also the kernel of
  /// its sequence alone, which an npu_plan takes for a call right after a call of the same program.
  npu_app create_dynamic_app(std::unique_ptr<npu_metadata> meta, bool plan_rerun = false) {
    if (plan_rerun && !meta->rerun)
      throw std::invalid_argument("npu_utils: plan_rerun needs a metadata with rerun");
    const npu_app app = add_app(std::move(meta), true);
    apps_.back().plan_rerun = plan_rerun;
    return app;
  }

  /// The runlist `name`, made on first use.
  npu_runlist &runlist(const std::string &name) {
    for (auto &runlist : runlists_)
      if (runlist->name() == name)
        return *runlist;
    if (built_)
      throw std::logic_error("npu_utils: new runlist '" + name + "' after build");
    runlists_.emplace_back(new npu_runlist(*this, name));
    return *runlists_.back();
  }
  npu_dynamic_list &dynamic_list() { return dynamic_list_; }

  /// Every runlist's kernels and the dynamic apps' in one ELF, the hw_context, every run.
  void build() {
    if (built_)
      throw std::logic_error("npu_utils: build twice");
    const auto start = std::chrono::steady_clock::now();
    const auto elapsed_ms = [&] {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };

    plan_state plan(package_dir_, fill_idle_ucs_, any_fused());
    for (auto &rl : runlists_)
      plan_runlist(*rl, plan);
    plan_dynamic_apps(plan);

    const launch::SequenceMap sequences = make_sequences();
    launch::BuiltPrograms programs = launch::build_programs(plan.list, sequences);
    if (plan.fused)
      programs = launch::fuse(programs, plan.groups);
    // no PT_LOAD headers: XRT reads the ELF about 9x faster (launch/cert/elf.hpp)
    result_ = launch::finish(std::move(programs), fill_idle_ucs_, false);
    elf_ms_ = elapsed_ms();

    load_elf_and_bind_runs();
    built_ = true;
    build_ms_ = elapsed_ms();
  }

  bool built() const { return built_; }
  /// After build(): kernels in the ELF, its bytes, the packet buffer's bytes.
  size_t kernel_count() const { return result_.kernel_names.size(); }
  size_t elf_bytes() const { return result_.elf.size(); }
  size_t packet_bytes() const { return result_.packets.size(); }
  /// Each kernel's control code (name, jobs, writes, waits ...), in ELF order.
  const std::vector<kernel_report> &kernel_reports() const { return result_.stats; }
  /// Whole build() (ELF + hw_context + runs), and the ELF part of it, in ms.
  double build_ms() const { return build_ms_; }
  double elf_ms() const { return elf_ms_; }

private:
  friend class npu_app;
  friend class npu_runlist;
  friend class npu_dynamic_list;
  friend class npu_plan;
  struct app_entry {
    std::string name; // a{index}_{program, '/' as '_'}: its kernels' names in the ELF
    std::unique_ptr<npu_metadata> meta;
    bool dynamic = false;
    size_t dynamic_kernel = 0; // its cold kernel, after build()
    bool plan_rerun = false;   // a dynamic app: it has a kernel of its sequence alone (npu_plan)
    size_t rerun_kernel = 0;   // that kernel, after build()
  };

  npu_app add_app(std::unique_ptr<npu_metadata> meta, bool dynamic) {
    if (!meta || !meta->seq_gen)
      throw std::invalid_argument("npu_utils: create_app needs a metadata object with a seq_gen");
    if (built_)
      throw std::logic_error("npu_utils: create_app after build");
    // the program may be "<op>/<program>" (a package of several programs): no '/' in kernel names
    std::string name = std::format("a{}_{}", apps_.size(), meta->program);
    std::replace(name.begin(), name.end(), '/', '_');
    apps_.push_back({std::move(name), std::move(meta), dynamic, 0});
    return npu_app(this, apps_.size() - 1);
  }
  /// `app` is one of this manager's.
  size_t index_of(const npu_app &app) const {
    if (app.manager_ != this)
      throw std::invalid_argument("npu_utils: an app of another manager");
    return app.index_;
  }
  void set_buffers(xrt::run &run, const std::vector<xrt::bo> &buffers) {
    run.set_arg(detail::kPacketArg, packets_);
    for (size_t index = 0; index < buffers.size(); ++index)
      run.set_arg((int)(detail::kFirstBufferArg + index), buffers[index]);
  }

  struct plan_state {
    launch::ConfigList list;
    bool fused = false;
    std::vector<launch::FuseGroup> groups;
    std::map<std::string, size_t> config_of;
    std::map<std::string, size_t> group_of;

    plan_state(const std::string &dir, bool fill_idle, bool any_fused)
        : list{.package_dir = dir,
               .transport = launch::Transport::packets,
               .configs = {},
               .packet_arg = detail::kPacketArg,
               .fill_idle_ucs = fill_idle},
          fused(any_fused) {}

    size_t intern_config(launch::Config config, const std::string &prev) {
      const std::optional<launch::AppBank> next = config.next();
      const std::string key =
          std::format("{}|{}|{}|{}|{}|{}|{}", (int)config.kind(), prev, config.run().app, config.run().bank,
                      next ? next->app : "", next ? next->bank : -1, config.sequence);
      auto found = config_of.find(key);
      if (found == config_of.end()) {
        // launch's name says the kind, programs and banks; no '/' of "<op>/<program>" in kernel names
        config.name = std::format("k{}_{}", list.configs.size(), config.name);
        std::replace(config.name.begin(), config.name.end(), '/', '_');
        found = config_of.emplace(key, list.configs.size()).first;
        list.configs.push_back(std::move(config));
      }
      return found->second;
    }

    size_t intern_group(std::vector<launch::FuseStep> steps, std::string name_hint = "") {
      std::string key;
      for (const launch::FuseStep &st : steps) {
        key += std::to_string(st.program) + "@";
        for (unsigned a : st.arg_map)
          key += std::to_string(a) + ",";
        key += ";";
      }
      auto found = group_of.find(key);
      if (found == group_of.end()) {
        const size_t idx = groups.size();
        const std::string name =
            name_hint.empty() ? std::format("g{}_chain_{}", idx, steps.size()) : std::move(name_hint);
        found = group_of.emplace(std::move(key), idx).first;
        groups.push_back({name, std::move(steps)});
      }
      return found->second;
    }
  };

  struct packed_group {
    size_t end = 0;
    std::vector<xrt::bo> buffers;
    std::vector<std::vector<unsigned>> arg_maps;
  };

  bool any_fused() const {
    return std::any_of(runlists_.begin(), runlists_.end(), [](const auto &rl) { return rl->chain_group_ > 1; });
  }

  /// Pack up to `max_calls` consecutive calls into one group, deduplicating shared BOs.
  static packed_group pack_group(const std::vector<npu_runlist::call> &calls, size_t start, size_t max_calls,
                                 size_t max_bufs) {
    packed_group out{.end = start};
    if (max_calls == 1) {
      out.end = start + 1;
      out.buffers = calls[start].buffers;
      return out;
    }
    while (out.end < calls.size() && (out.end - start) < max_calls) {
      std::vector<xrt::bo> next_bufs = out.buffers;
      std::vector<unsigned> am(detail::kFirstBufferArg + calls[out.end].buffers.size(), 0);
      am[detail::kPacketArg] = detail::kPacketArg;
      for (size_t b = 0; b < calls[out.end].buffers.size(); ++b) {
        const xrt::bo &bo = calls[out.end].buffers[b];
        size_t pos = 0;
        while (pos < next_bufs.size() && !(next_bufs[pos] == bo))
          ++pos;
        if (pos == next_bufs.size())
          next_bufs.push_back(bo);
        am[detail::kFirstBufferArg + b] = static_cast<unsigned>(detail::kFirstBufferArg + pos);
      }
      if (out.end > start && next_bufs.size() > max_bufs)
        break;
      out.buffers = std::move(next_bufs);
      out.arg_maps.push_back(std::move(am));
      ++out.end;
    }
    return out;
  }

  /// Pick the single-op launch::Config for `calls[index]` given the two resident PM banks.
  size_t plan_step(const npu_runlist &rl, size_t index, bool force_restart, std::string (&resident)[2],
                   plan_state &plan) const {
    const auto &calls = rl.calls_;
    const std::string &program = apps_[calls[index].app].meta->program;
    const std::string prev = index ? apps_[calls[index - 1].app].meta->program : "";
    size_t ahead = index + 1;
    while (ahead < calls.size() && apps_[calls[ahead].app].meta->program == program)
      ++ahead;
    const std::string upcoming = ahead < calls.size() ? apps_[calls[ahead].app].meta->program : "";

    launch::Config config;
    if (force_restart) {
      config = upcoming.empty() ? launch::cold(program) : launch::chain_start({program, 0}, {upcoming, 1});
      resident[0] = program;
      resident[1] = upcoming;
    } else if (program == prev && apps_[calls[index].app].meta->rerun && apps_[calls[index - 1].app].meta->rerun) {
      config = launch::rerun(program);
    } else {
      const int bank = resident[0] == program ? 0 : 1;
      if (resident[bank] != program)
        throw std::logic_error("npu_utils: runlist '" + rl.name() + "': '" + program + "' not in a bank");
      std::optional<launch::AppBank> next;
      if (program != prev && !upcoming.empty() && resident[1 - bank] != upcoming) {
        next = launch::AppBank{upcoming, 1 - bank};
        resident[1 - bank] = upcoming;
      }
      config = launch::warm(prev, {program, bank}, next);
    }
    config.sequence = apps_[calls[index].app].name;
    return plan.intern_config(std::move(config), prev);
  }

  void plan_runlist(npu_runlist &rl, plan_state &plan) const {
    rl.grouped_runs_.clear();
    std::string resident[2];
    for (size_t g_start = 0, run_index = 0; g_start < rl.calls_.size(); ++run_index) {
      // A run that opens an xrt::runlist or hits driver run 8 of a 24-run XRT chain restarts cold.
      const bool restart = (run_index % max_runs_ == 0 || run_index % xrt_chain_runs == chain_hang_run);
      packed_group grp = pack_group(rl.calls_, g_start, rl.chain_group_, rl.chain_max_buffers_);
      size_t kernel_idx = 0;
      if (!plan.fused) {
        kernel_idx = plan_step(rl, g_start, restart, resident, plan);
      } else if (grp.end - g_start == 1) {
        const size_t cfg_idx = plan_step(rl, g_start, restart, resident, plan);
        kernel_idx = plan.intern_group({{cfg_idx, {}}}, plan.list.configs[cfg_idx].name);
      } else {
        std::vector<launch::FuseStep> steps;
        steps.reserve(grp.end - g_start);
        for (size_t i = g_start; i < grp.end; ++i)
          steps.push_back({plan_step(rl, i, i == g_start && restart, resident, plan), std::move(grp.arg_maps[i - g_start])});
        kernel_idx = plan.intern_group(std::move(steps));
      }
      rl.grouped_runs_.push_back({kernel_idx, std::move(grp.buffers), restart});
      g_start = grp.end;
    }
  }

  void plan_dynamic_apps(plan_state &plan) {
    for (app_entry &entry : apps_) {
      if (!entry.dynamic)
        continue;
      launch::Config config = launch::cold(entry.meta->program, "cold_" + entry.name);
      config.sequence = entry.name;
      const size_t cfg_idx = plan.list.configs.size();
      plan.list.configs.push_back(std::move(config));
      entry.dynamic_kernel = plan.fused ? plan.intern_group({{cfg_idx, {}}}, plan.list.configs[cfg_idx].name) : cfg_idx;
      if (!entry.plan_rerun)
        continue;
      launch::Config again = launch::rerun(entry.meta->program, "rerun_" + entry.name);
      again.sequence = entry.name;
      const size_t again_idx = plan.list.configs.size();
      plan.list.configs.push_back(std::move(again));
      entry.rerun_kernel = plan.fused ? plan.intern_group({{again_idx, {}}}, plan.list.configs[again_idx].name) : again_idx;
    }
  }

  launch::SequenceMap make_sequences() const {
    launch::SequenceMap sequences;
    for (const app_entry &entry : apps_)
      sequences.emplace(entry.name, [meta = entry.meta.get()](launch::Rt &rt) {
        npu_sequence seq(rt);
        meta->seq_gen(seq, meta);
      });
    return sequences;
  }

  void load_elf_and_bind_runs() {
    std::istringstream elf(std::string(result_.elf.begin(), result_.elf.end()));
    context_ = xrt::hw_context(device_, xrt::elf(elf));
    packets_ = xrt::ext::bo{device_, std::max<size_t>(result_.packets.size(), 4096)};
    std::memcpy(packets_.map<char *>(), result_.packets.data(), result_.packets.size());
    packets_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (const std::string &name : result_.kernel_names)
      kernels_.emplace_back(xrt::ext::kernel(context_, name));
    for (auto &rl : runlists_) {
      for (const npu_runlist::grouped_run &gr : rl->grouped_runs_)
        set_buffers(rl->runs_.emplace_back(kernels_[gr.kernel]), gr.buffers);
      for (size_t first = 0; first < rl->runs_.size(); first += max_runs_) {
        xrt::runlist &part = rl->lists_.emplace_back(context_);
        for (size_t index = first; index < std::min(rl->runs_.size(), first + max_runs_); ++index)
          part.add(rl->runs_[index]);
      }
    }
    dynamic_list_.used_.assign(apps_.size(), 0);
    dynamic_list_.runs_.resize(apps_.size());
  }

  xrt::device &device_;
  std::string package_dir_;
  size_t max_runs_;
  bool fill_idle_ucs_;
  std::vector<app_entry> apps_;
  std::vector<std::unique_ptr<npu_runlist>> runlists_;
  npu_dynamic_list dynamic_list_{*this};
  bool built_ = false;
  launch::Result result_;
  xrt::hw_context context_;
  xrt::bo packets_;
  std::vector<xrt::kernel> kernels_;
  double build_ms_ = 0, elf_ms_ = 0;
};

inline const std::string &npu_app::name() const {
  if (!manager_)
    throw std::logic_error("npu_utils: an empty npu_app");
  return manager_->apps_[index_].name;
}

inline void npu_runlist::add(const npu_app &app, std::vector<xrt::bo> buffers) {
  if (manager_.built())
    throw std::logic_error("npu_utils: runlist '" + name_ + "': add after build");
  const size_t index = manager_.index_of(app);
  if (manager_.apps_[index].dynamic)
    throw std::invalid_argument("npu_utils: dynamic app '" + app.name() + "' in runlist '" + name_ + "'");
  calls_.push_back({index, std::move(buffers)});
}

inline void npu_runlist::execute() {
  if (lists_.empty())
    throw std::logic_error("npu_utils: runlist '" + name_ + "' is not built or is empty");
  detail::submit_log::get().execute(name_, runs_.size());
  // several lists run in order: each waits for the one before it
  for (size_t index = 0; index + 1 < lists_.size(); ++index) {
    lists_[index].execute();
    lists_[index].wait();
  }
  lists_.back().execute();
}

inline void npu_runlist::wait() {
  try {
    lists_.back().wait();
  } catch (const std::exception &e) {
    detail::submit_log::get().fail(name_, e.what());
    throw;
  }
  detail::submit_log::get().done(name_);
}

inline bool npu_plan::next_place() {
  if (!manager_.built_)
    throw std::logic_error("npu_utils: a plan is filled after build()");
  if (list_count_ == 0 || in_last_ == manager_.max_runs_) {
    if (list_count_ == lists_.size())
      lists_.emplace_back(manager_.context_);
    ++list_count_;
    in_last_ = 0;
  }
  return in_last_ == 0 || in_last_ % xrt_chain_runs == chain_hang_run;
}

inline xrt::run &npu_plan::append(size_t kernel) {
  if (runs_.empty()) {
    runs_.resize(manager_.kernels_.size());
    used_.assign(manager_.kernels_.size(), 0);
  }
  if (used_[kernel] == runs_[kernel].size())
    runs_[kernel].emplace_back(manager_.kernels_[kernel]).set_arg(detail::kPacketArg, manager_.packets_);
  xrt::run &run = runs_[kernel][used_[kernel]++];
  lists_[list_count_ - 1].add(run);
  ++in_last_;
  ++run_count_;
  return run;
}

inline void npu_plan::add(const npu_runlist &runlist) {
  for (const npu_runlist::grouped_run &grouped : runlist.grouped_runs_) {
    if (next_place() && !grouped.restart)
      throw std::logic_error(std::format("npu_utils: plan run {}: a run of runlist '{}' that does not reset the array is at a "
                                         "place that must (fuse the runlist into one run: set_chain_group)",
                                         run_count_, runlist.name()));
    xrt::run &run = append(grouped.kernel);
    for (size_t i = 0; i < grouped.buffers.size(); ++i)
      run.set_arg((int)(detail::kFirstBufferArg + i), grouped.buffers[i]);
  }
  rerun_program_.clear();
}

inline void npu_plan::add(const npu_app &app, std::span<const xrt::bo> buffers) {
  const npu_app_manager::app_entry &entry = manager_.apps_[manager_.index_of(app)];
  if (!entry.dynamic)
    throw std::logic_error("npu_utils: plan call of '" + entry.name + "' needs create_dynamic_app");
  const bool must_reset = next_place();
  const bool again = !must_reset && entry.plan_rerun && rerun_program_ == entry.meta->program;
  xrt::run &run = append(again ? entry.rerun_kernel : entry.dynamic_kernel);
  for (size_t i = 0; i < buffers.size(); ++i)
    run.set_arg((int)(detail::kFirstBufferArg + i), buffers[i]);
  rerun_program_ = entry.plan_rerun ? entry.meta->program : "";
}

inline npu_dynamic_list::cached_run &npu_dynamic_list::take_run(const npu_app &app) {
  const size_t index = manager_.index_of(app);
  if (!manager_.built_ || !manager_.apps_[index].dynamic)
    throw std::logic_error("npu_utils: dynamic call of '" + app.name() + "' needs create_dynamic_app and build()");
  std::deque<cached_run> &runs = runs_[index];
  size_t &used = used_[index];
  if (used == runs.size()) {
    cached_run &fresh = runs.emplace_back(
        cached_run{xrt::run(manager_.kernels_[manager_.apps_[index].dynamic_kernel]), {}});
    fresh.run.set_arg(detail::kPacketArg, manager_.packets_);
  }
  return runs[used++];
}

inline void npu_dynamic_list::bind_changed(cached_run &entry, const xrt::bo *const *buffers, size_t count) {
  if (entry.bound.size() < count)
    entry.bound.resize(count);
  for (size_t i = 0; i < count; ++i)
    if (!entry.bound[i] || !(entry.bound[i] == *buffers[i])) {
      entry.run.set_arg((int)(detail::kFirstBufferArg + i), *buffers[i]);
      entry.bound[i] = *buffers[i];
    }
}

inline void npu_dynamic_list::push_run(xrt::run &run) {
  if (list_count_ == started_ || in_last_ == manager_.max_runs_) {
    if (list_count_ == lists_.size())
      lists_.emplace_back(manager_.context_);
    ++list_count_;
    in_last_ = 0;
  }
  lists_[list_count_ - 1].add(run);
  ++in_last_;
}

inline void npu_dynamic_list::add(const npu_app &app, std::span<const xrt::bo> buffers) {
  cached_run &entry = take_run(app);
  if (entry.bound.size() < buffers.size())
    entry.bound.resize(buffers.size());
  for (size_t i = 0; i < buffers.size(); ++i)
    if (!entry.bound[i] || !(entry.bound[i] == buffers[i])) {
      entry.run.set_arg((int)(detail::kFirstBufferArg + i), buffers[i]);
      entry.bound[i] = buffers[i];
    }
  push_run(entry.run);
}

inline void npu_dynamic_list::add_ptrs(const npu_app &app, const xrt::bo *const *buffers, size_t count) {
  cached_run &entry = take_run(app);
  bind_changed(entry, buffers, count);
  push_run(entry.run);
}

inline void npu_dynamic_list::add_batch(std::span<const call_spec> batch) {
  for (const call_spec &spec : batch)
    add_ptrs(spec.app, spec.buffers, spec.count);
}

inline void npu_dynamic_list::execute() {
  if (list_count_ == 0)
    throw std::logic_error("npu_utils: empty dynamic list");
  size_t runs = 0;
  for (size_t u : used_)
    runs += u;
  detail::submit_log::get().execute("dynamic", runs);
  start_part();
}

inline void npu_dynamic_list::start_part() {
  if (list_count_ == started_)
    return;
  // several lists of a part run in order: each waits for the one before it
  for (; started_ + 1 < list_count_; ++started_) {
    lists_[started_].execute();
    lists_[started_].wait();
    waited_ = started_ + 1;
  }
  lists_[started_++].execute();
}

} // namespace npu_utils
