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
// Everything is declared before build(): a new app or runlist afterwards needs
// a new manager. Implemented on the launch library (aie4-launchlib/launchlib/include/launch), which
// nothing above this layer names.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/npu_sequence.hpp"
#include "npu_utils/submit_log.hpp"

#include "launch/launch.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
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
  size_t size() const { return calls_.size(); }
  const std::string &name() const { return name_; }

private:
  friend class npu_app_manager;
  struct call {
    size_t app;
    std::vector<xrt::bo> buffers;
    size_t kernel = 0; // in the manager's kernel list
  };
  npu_runlist(npu_app_manager &manager, std::string name) : manager_(manager), name_(std::move(name)) {}

  npu_app_manager &manager_;
  std::string name_;
  std::vector<call> calls_;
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

class npu_app_manager {
public:
  /// `package_dir`: the apps' array programs (one folder each). `max_runs`: the
  /// most runs one xrt::runlist takes; a longer npu_runlist becomes several. `fill_idle_ucs`: every kernel gives work
  /// to every uC that any kernel uses (launch::ConfigList::fill_idle_ucs; +1 to +3 us for a call that used fewer
  /// uCs). Keep it true: a uC with no work in a call of a runlist can end in ERT_CMD_STATE_TIMEOUT (STEP 7e).
  npu_app_manager(xrt::device &device, std::string package_dir, size_t max_runs = default_max_runs,
                  bool fill_idle_ucs = true)
      : device_(device), package_dir_(std::move(package_dir)), max_runs_(max_runs), fill_idle_ucs_(fill_idle_ucs) {}
  npu_app_manager(const npu_app_manager &) = delete;
  npu_app_manager &operator=(const npu_app_manager &) = delete;

  /// A new app of op metadata `meta` (the manager keeps it: seq_gen reads it at build()).
  npu_app create_app(std::unique_ptr<npu_metadata> meta) { return add_app(std::move(meta), false); }
  /// A new app for npu_dynamic_list calls.
  npu_app create_dynamic_app(std::unique_ptr<npu_metadata> meta) { return add_app(std::move(meta), true); }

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
    launch::ConfigList list{.package_dir = package_dir_,
                            .transport = launch::Transport::packets,
                            .configs = {},
                            .packet_arg = detail::kPacketArg,
                            .fill_idle_ucs = fill_idle_ucs_};
    std::map<std::string, size_t> kernel_of; // a kernel's description -> its index in the list
    for (auto &runlist : runlists_) {
      std::vector<npu_runlist::call> &calls = runlist->calls_;
      std::string resident[2]; // the program in each PM bank, along the runlist
      for (size_t index = 0; index < calls.size(); ++index) {
        const std::string &program = apps_[calls[index].app].meta->program;
        const std::string prev = index ? apps_[calls[index - 1].app].meta->program : "";
        // the next different program: a repeat of this one writes no PM, so this call preloads it
        size_t ahead = index + 1;
        while (ahead < calls.size() && apps_[calls[ahead].app].meta->program == program)
          ++ahead;
        const std::string upcoming = ahead < calls.size() ? apps_[calls[ahead].app].meta->program : "";
        launch::Config config;
        // a call that opens an xrt::runlist (every max_runs_-th: a separate submit) or a driver
        // run 8 of an XRT 24-run chain starts the chain again: a warm call there hangs
        if (index % max_runs_ == 0 || index % xrt_chain_runs == chain_hang_run) {
          config = upcoming.empty() ? launch::cold(program) : launch::chain_start({program, 0}, {upcoming, 1});
          resident[0] = program;
          resident[1] = upcoming;
        } else if (program == prev && apps_[calls[index].app].meta->rerun && apps_[calls[index - 1].app].meta->rerun) {
          // the program is still running from the call before: only its runtime sequence
          config = launch::rerun(program);
        } else {
          // the call before (or the first of its program) preloaded it
          const int bank = resident[0] == program ? 0 : 1;
          if (resident[bank] != program)
            throw std::logic_error("npu_utils: runlist '" + runlist->name() + "': '" + program + "' not in a bank");
          // a repeat: reset and reload the state on its bank; the first call of the program preloaded the next.
          // Else preload the next one unless it is already in the other bank.
          std::optional<launch::AppBank> next;
          if (program != prev && !upcoming.empty() && resident[1 - bank] != upcoming) {
            next = launch::AppBank{upcoming, 1 - bank};
            resident[1 - bank] = upcoming;
          }
          config = launch::warm(prev, {program, bank}, next);
        }
        config.sequence = apps_[calls[index].app].name;
        const std::optional<launch::AppBank> next = config.next();
        const std::string description =
            std::format("{}|{}|{}|{}|{}|{}|{}", (int)config.kind(), prev, program, config.run().bank,
                        next ? next->app : "", next ? next->bank : -1, config.sequence);
        auto found = kernel_of.find(description);
        if (found == kernel_of.end()) {
          // launch's name says the kind, programs and banks (cold_<p>, <prev>_then_<p>_b<bank>_prep_<next>,
          // rerun_<p>); no '/' of "<op>/<program>" in kernel names
          config.name = std::format("k{}_{}", list.configs.size(), config.name);
          std::replace(config.name.begin(), config.name.end(), '/', '_');
          found = kernel_of.emplace(description, list.configs.size()).first;
          list.configs.push_back(config);
        }
        calls[index].kernel = found->second;
      }
    }
    for (size_t index = 0; index < apps_.size(); ++index)
      if (apps_[index].dynamic) {
        launch::Config config = launch::cold(apps_[index].meta->program, "cold_" + apps_[index].name);
        config.sequence = apps_[index].name;
        apps_[index].dynamic_kernel = list.configs.size();
        list.configs.push_back(config);
      }
    launch::SequenceMap sequences;
    for (const app_entry &entry : apps_)
      sequences.emplace(entry.name, [meta = entry.meta.get()](launch::Rt &rt) {
        npu_sequence seq(rt);
        meta->seq_gen(seq, meta);
      });
    result_ = launch::build(list, sequences);
    elf_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    std::istringstream elf(std::string(result_.elf.begin(), result_.elf.end()));
    context_ = xrt::hw_context(device_, xrt::elf(elf));
    packets_ = xrt::ext::bo{device_, std::max<size_t>(result_.packets.size(), 4096)};
    std::memcpy(packets_.map<char *>(), result_.packets.data(), result_.packets.size());
    packets_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (const std::string &name : result_.kernel_names)
      kernels_.emplace_back(xrt::ext::kernel(context_, name));
    for (auto &runlist : runlists_) {
      for (const npu_runlist::call &call : runlist->calls_)
        set_buffers(runlist->runs_.emplace_back(kernels_[call.kernel]), call.buffers);
      for (size_t first = 0; first < runlist->runs_.size(); first += max_runs_) {
        xrt::runlist &part = runlist->lists_.emplace_back(context_);
        for (size_t index = first; index < std::min(runlist->runs_.size(), first + max_runs_); ++index)
          part.add(runlist->runs_[index]);
      }
    }
    dynamic_list_.used_.assign(apps_.size(), 0);
    dynamic_list_.runs_.resize(apps_.size());
    built_ = true;
    build_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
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
  struct app_entry {
    std::string name; // a{index}_{program, '/' as '_'}: its kernels' names in the ELF
    std::unique_ptr<npu_metadata> meta;
    bool dynamic = false;
    size_t dynamic_kernel = 0; // its cold kernel, after build()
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
  calls_.push_back({index, std::move(buffers), 0});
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
