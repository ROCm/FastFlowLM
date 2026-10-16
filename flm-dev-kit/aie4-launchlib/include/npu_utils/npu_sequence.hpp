//===- npu_sequence.hpp - a runtime sequence built in software --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// A runtime sequence: load_pdi, transfers and waits, accumulated and then
// emitted as CERT pages.  The emitters are named as in FastFlowLM's aie2p
// npu_sequence.
//
//   seq.load_pdi(vadd);
//   seq.npu_dma_memcpy_nd(a);  seq.npu_dma_memcpy_nd(b);
//   seq.npu_dma_wait(a);       seq.npu_dma_wait(b);
//
// Order.  One uC runs the sequence, and a WAIT_TCTS blocks it, so commands
// are interleaved across columns when emitted (the column scheduler):
//
//   1. Within a column, written order is kept.  A transfer's commands belong
//      to its column; a command bound to the next goes with it.
//   2. Across columns nothing is ordered except by
//      - a load_pdi: everything before it runs before it, and after after;
//      - fence(): everything of the listed columns written before it runs
//        before everything of theirs written after;
//      - a raw register command (npu_write32, npu_maskwrite, npu_read32,
//        npu_write32_reg) or a force_one_page group: a fence on every
//        column, and runs alone;
//      - npu_dma_done(t) / npu_dma_assume_done(t): t's column waits for
//        every column whose wait was written since t was pushed;
//      - a DDR hazard: a transfer on another column that reads or writes
//        what an earlier transfer wrote (or writes what it read) waits for
//        every command of that column written before it.  Bytes are compared
//        after bind_args, per dispatch argument: two arguments aliasing one
//        buffer need fence().
//   3. A wait stays after every push written between its transfer's push and
//      itself, on any column: that push may be what lets the transfer finish
//      (y pushed, then the x that feeds it, then y waited for).
//   4. Every ready push goes before any wait, and the wait chosen is the one
//      whose transfer was pushed first.
//
// So a writer may queue column 0's blocks, then column 1's, and they still
// run side by side.  What 3 cannot see is a transfer that needs another
// column's push written before its own: fence() those.  A design whose
// streams are paced by when the shims are armed rather than by locks (a core
// stream straight into a shim, qwen3.6's layer_block) needs
// set_column_reorder(false), which emits written order exactly.
//
// A uC register lasts one job and a page is one job, so a READ_32 and the
// WRITE_32_D that uses it share a group (docs/cert_registers.html):
//
//   seq.force_one_page_begin();
//   seq.npu_read32(src, 0);  seq.npu_write32_reg(dst, 0);
//   seq.force_one_page_end();
//
//===----------------------------------------------------------------------===//

#pragma once

#include "cert_asm.hpp"
#include "instr_utils/npu_cmd.hpp"
#include "instr_utils/npu_cmd_ddr.hpp"
#include "instr_utils/npu_cmd_maskwrite.hpp"
#include "instr_utils/npu_cmd_read.hpp"
#include "instr_utils/npu_cmd_wait.hpp"
#include "instr_utils/npu_cmd_write.hpp"
#include "instr_utils/npu_cmd_write_dma.hpp"
#include "array_addresses.hpp"
#include "ctrl_packet.hpp"
#include "shim_bd.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// Where a load_pdi falls in a sequence.
struct PdiLoad {
  unsigned at;     ///< index into the command list
  uint32_t pdi_id; ///< the id register_asm() returned
  bool force;      ///< must run even if it repeats the last LOAD_PDI id
  uint32_t chain = 0; ///< nonzero: load_pdi_chain's chain, its LOAD_PDI id
};

/// load_pdi_chain's LOAD_PDI ids: kChainIdBase + chain, apart from the ids
/// build_elf numbers sections with from 1.
constexpr uint32_t kChainIdBase = 0x100000;

/// Where npu_dma_queue_by_ctrl_packets finds its packets: control channel,
/// its first of two BDs, kernel argument and word offset.
struct CtrlPacketSource {
  int channel = 0;
  uint32_t bd_id = 0;
  uint32_t arg_index = 0;
  uint32_t offset_words = 0;
};


/// One LOAD_PDI as emitted: its id and section label.
struct PdiSection {
  uint32_t id;
  std::string label;
};

class npu_sequence {
public:
  /// One past the highest kernel argument any transfer patches.
  unsigned arg_count() const { return arg_count_; }

  const std::vector<PdiLoad> &loads() const { return loads_; }

  /// Bumped by every mutator, so npu_context can refuse a sequence that
  /// changed after its ELF was written.
  uint64_t sequence_version() const { return version_; }

  /// Off: emit the commands in written order exactly, see the top of this
  /// file.  On by default.
  void set_column_reorder(bool on) {
    reorder_ = on;
    ++version_;
  }

  /// Everything written before runs before everything written after, on
  /// every column (cols empty) or only between the listed columns.
  void fence(const std::vector<int> &cols = {}) {
    uint32_t mask = cols.empty() ? kAllColumns : 0;
    for (int c : cols) {
      if (c < 0 || c >= kNumColumns)
        throw std::out_of_range("fence names column " + std::to_string(c) +
                                ", outside the partition");
      mask |= 1u << c;
    }
    fences_.push_back(Fence{cmds_.size(), mask, mask});
    ++version_;
  }

  /// Load array image `pdi_id`.  It discards the previous image, so every
  /// transfer before it must already be waited for.
  ///
  /// The firmware skips a LOAD_PDI whose id is the one it ran last, and
  /// remembers across dispatches.  Only a sequence's single load can repeat
  /// that way.  Leave `force` off when the array still holds this image on
  /// the next dispatch (one app run again and again, nothing torn down): the
  /// skip is then free.  Set it when the sequence resets channels or routes
  /// after the load, so the load must really run each dispatch; the
  /// sequence then ends with a LOAD_PDI of an empty image.
  void load_pdi(uint32_t pdi_id, bool force = false) {
    if (group_open())
      throw std::logic_error("load_pdi inside a force_one_page group: a load "
                             "is a page of its own");
    loads_.push_back(PdiLoad{(unsigned)cmds_.size(), pdi_id, force});
    // The previous stage's BDs are gone, so bd ids may repeat from here.
    in_flight_.clear();
    ddr_uses_.clear();
    ++version_;
  }

  /// Load `pdi_id` under a LOAD_PDI id every sequence of chain `chain` (> 0)
  /// shares, across entry points: dispatches of one chain back to back load
  /// the image once, and every later one skips its load and runs on the
  /// array as the one before left it.  So a chain's sequences hand nothing
  /// over: end a run of them with a sequence of the same chain that does
  /// (with `force`, so it ends on another id and the next chain's first load
  /// runs).  The chain's first dispatch must follow some other id.
  void load_pdi_chain(uint32_t pdi_id, uint32_t chain, bool force = false) {
    if (chain == 0)
      throw std::invalid_argument("load_pdi_chain: chain 0 is no chain");
    load_pdi(pdi_id, force);
    loads_.back().chain = chain;
  }

  /// Bind the argument indices of the transfers that follow: a kernel's arg i
  /// becomes `bindings[i]`.  Lets several kernels, each written against its
  /// own argument list, share one dispatch's buffers.  Empty: no remapping.
  void bind_args(std::vector<ArgBinding> bindings) {
    bindings_ = std::move(bindings);
  }

  /// Queue one DDR<->array transfer.  Does not wait -- see npu_dma_wait.
  /// t.enqueue = false only writes the BD: something else starts it.
  void npu_dma_memcpy_nd(const ShimTransfer &t) {
    npu_dma_write_bd(t);
    if (!t.enqueue)
      return;
    in_flight_.back().push = cmds_.size();
    add<npu_write_cmd>(kind::push, t.column,
                       shim_dma_queue_address(t.column, t.channel, t.direction),
                       queue_command(t.bd_id, t.repeat_count, t.issue_token));
  }

  /// npu_dma_memcpy_nd without the push: something else starts the BD.
  void npu_dma_write_bd(const ShimTransfer &kt) {
    const ShimTransfer t = bound(kt);
    check_transfer(t);
    note_hazards(t);
    const unsigned index = next_data_index_++;
    const size_t first = cmds_.size();

    // Patch the template's address first: the block write copies those words.
    add<npu_ddr_cmd>(kind::local, t.column, index, (uint16_t)t.arg_index);
    add<npu_dma_block_cmd>(kind::local, t.column, index, t);

    // The token goes to the controller of the transfer's column (the design's
    // controller_id).  A wrong one never arrives and the dispatch times out.
    add<npu_maskwrite_cmd>(
        kind::local, t.column,
        shim_dma_control_address(t.column, t.channel, t.direction),
        kControllerIdMask, (uint32_t)t.column << kControllerIdShift);

    arg_count_ = std::max(arg_count_, t.arg_index + 1u);
    in_flight_.push_back(InFlight{t, first});
  }

  /// Write `t`'s BD; shim_offset_queue_packets words at `src` offset and push
  /// it.  Waits for the packets, not for `t`: queue other transfers first.
  void npu_dma_queue_by_ctrl_packets(const ShimTransfer &t,
                                     const CtrlPacketSource &src) {
    npu_dma_write_bd(t);

    // One BD per packet: only the end of a BD ends a packet.
    ShimTransfer offset{.column = t.column, .channel = src.channel, .direction = CTRL_MM2S, .bd_id = src.bd_id};
    offset.assign_buffer(src.arg_index, src.offset_words, {kOffsetPacketWords}).make_dim("w -> w");
    ShimTransfer queue{.column = t.column, .channel = src.channel, .direction = CTRL_MM2S, .bd_id = src.bd_id + 1};
    queue.assign_buffer(src.arg_index, src.offset_words + kOffsetPacketWords, {kQueuePacketWords}).make_dim("w -> w");

    npu_dma_memcpy_nd(offset);
    npu_dma_memcpy_nd(queue);
    npu_dma_wait(offset);
    npu_dma_wait(queue);
  }

  /// Block until this transfer's completion token arrives.
  void npu_dma_wait(const ShimTransfer &t) {
    // Without a token this would hang with no output.
    if (!t.issue_token)
      throw std::invalid_argument(
          "npu_dma_wait on a transfer queued with issue_token = false: "
          "no token will ever arrive");
    const size_t at = cmds_.size();
    add<npu_wait_cmd>(kind::wait, t.column, t.column, t.channel, t.direction);
    waits_.push_back(Wait{at, retire(t)});
  }

  /// No command: `t` is known done because a transfer waited for since
  /// could not have finished without it (a token-less x or weight BD whose
  /// consumer's output was waited on).  Frees its bd_id for reuse.
  void npu_dma_assume_done(const ShimTransfer &t) { assume_done(t); }

  /// Forget the oldest in-flight transfer on `t`'s channel without waiting:
  /// for a BD pushed with no token whose end another wait already covers.
  void npu_dma_done(const ShimTransfer &t) { assume_done(t); }

  /// Raw register writes.  Value before mask, as in FastFlowLM.
  void npu_write32(uint32_t address, uint32_t value) {
    add<npu_write_cmd>(kind::raw, column_of(address), address, value);
  }

  void npu_maskwrite(uint32_t address, uint32_t value, uint32_t mask) {
    add<npu_maskwrite_cmd>(kind::raw, column_of(address), address, mask, value);
  }

  /// Keep every command queued until force_one_page_end() on one page, as a
  /// unit: a page is one job, and a job's r0..r7 do not reach the next.
  void force_one_page_begin() {
    if (group_open())
      throw std::logic_error("force_one_page_begin: a group is already open");
    group_begin_ = cmds_.size();
    loaded_regs_ = 0;
    ++version_;
  }

  void force_one_page_end() {
    if (!group_open())
      throw std::logic_error("force_one_page_end without force_one_page_begin");
    const size_t from = group_begin_;
    group_begin_ = kNoGroup;
    loaded_regs_ = 0;
    size_t bytes = 0;
    for (size_t i = from; i < cmds_.size(); ++i)
      bytes += cmds_[i]->cert_bytes();
    if (bytes > cert::job_budget())
      throw std::length_error(
          "force_one_page group needs " + std::to_string(bytes) +
          " bytes and a page holds " + std::to_string(cert::job_budget()));
    if (cmds_.size() > from)
      groups_[from] = cmds_.size();
    ++version_;
  }

  /// READ_32: array register `address` into uC register `reg`, r0..r7 only.
  /// Inside a force_one_page group, with the npu_write32_reg that uses it.
  void npu_read32(uint32_t address, uint32_t reg) {
    check_group_register("npu_read32", reg);
    add<npu_read_cmd>(kind::raw, column_of(address), address, reg);
    loaded_regs_ |= 1u << reg;
  }

  /// WRITE_32_D: uC register `reg` to array address `address`.  `reg` must be
  /// loaded by an npu_read32 earlier in the same group.
  void npu_write32_reg(uint32_t address, uint32_t reg) {
    check_group_register("npu_write32_reg", reg);
    if (!(loaded_regs_ & (1u << reg)))
      throw std::logic_error("npu_write32_reg of r" + std::to_string(reg) +
                             " with no npu_read32 of it earlier in this "
                             "force_one_page group");
    add<npu_write_reg_cmd>(kind::raw, column_of(address), address, reg);
  }

  /// Emit the sequence as pages: one per load, and one or more per run of
  /// commands between loads.  Returns one past the last job id used.
  ///
  /// `sections` gives each load's LOAD_PDI, in load order; any beyond the
  /// last load are emitted at the very end.
  int emit_pages(cert::Program &p, int first_job_id,
                 const std::vector<PdiSection> &sections) const {
    if (sections.size() < loads_.size())
      throw std::invalid_argument("emit_pages needs one section per load");
    if (group_open())
      throw std::logic_error("sequence compiled with a force_one_page group "
                             "still open");

    std::vector<int64_t> emitted(cmds_.size(), -1);
    int job_id = first_job_id;
    size_t done = 0; // commands emitted so far
    for (size_t i = 0; i < loads_.size(); ++i) {
      if (loads_[i].at > done)
        job_id = emit_command_pages(p, job_id,
                                    schedule(done, loads_[i].at, emitted));
      job_id = emit_load(p, job_id, sections[i]);
      done = loads_[i].at;
    }
    if (done < cmds_.size())
      job_id = emit_command_pages(p, job_id,
                                  schedule(done, cmds_.size(), emitted));
    for (size_t i = loads_.size(); i < sections.size(); ++i)
      job_id = emit_load(p, job_id, sections[i]);
    return job_id;
  }

private:
  ShimTransfer bound(const ShimTransfer &kt) const {
    if (bindings_.empty())
      return kt;
    if (kt.arg_index >= bindings_.size())
      throw std::out_of_range("transfer names argument " +
                              std::to_string(kt.arg_index) +
                              ", which has no binding");
    const ArgBinding &b = bindings_[kt.arg_index];
    if (b.byte_offset * 8 % kt.element_bits != 0)
      throw std::invalid_argument("argument binding offset is not a whole "
                                  "number of elements");
    ShimTransfer t = kt;
    t.arg_index = b.arg;
    const uint64_t off =
        t.offset_elements + b.byte_offset * 8 / kt.element_bits;
    if (off * kt.element_bits / 8 > 0xffffffffull)
      throw std::out_of_range("argument binding offset past 4 GB");
    t.offset_elements = (uint32_t)off;
    return t;
  }

  static constexpr size_t kNoGroup = ~size_t(0);

  bool group_open() const { return group_begin_ != kNoGroup; }

  // r8..r23 are global, and READ_32 into one asserts the firmware on npu3
  // (docs/cert_registers.html).
  void check_group_register(const char *what, uint32_t reg) const {
    if (!group_open())
      throw std::logic_error(std::string(what) +
                             " outside a force_one_page group: the register "
                             "does not outlive its page");
    if (reg > 7)
      throw std::invalid_argument("uC register r" + std::to_string(reg) +
                                  " is global; use a job-local r0..r7");
  }

  /// The last command of the unit starting at `i`: a group, or a command
  /// bound to the next one, is cut with what it holds.
  size_t unit_last(size_t i, size_t to) const {
    size_t last = i;
    for (;;) {
      auto g = groups_.upper_bound(last);
      if (g != groups_.begin() && std::prev(g)->second - 1 > last) {
        last = std::prev(g)->second - 1;
        continue;
      }
      if (last + 1 < to && cmds_[last]->binds_next()) {
        ++last;
        continue;
      }
      return last;
    }
  }

  /// What a command is to the column scheduler.  `raw` is a fence.
  enum class kind : uint8_t { local, push, wait, raw };

  /// Commands [first, last], cut and emitted as one.
  struct Unit {
    size_t first, last;
  };

  /// Commands of `after`'s columns written from `at` on wait for every
  /// command of `before`'s columns written before it.
  struct Fence {
    size_t at;
    uint32_t before, after;
  };

  /// The wait at `at` retires the transfer pushed by command `push`.
  struct Wait {
    size_t at, push;
  };

  /// Command `at` waits for command `pred`, on another column.
  struct Hazard {
    size_t at, pred;
  };

  struct InFlight {
    ShimTransfer t;
    size_t push; ///< its push, or its first command when it has none
  };

  /// Bytes [begin, end) of argument `arg` a transfer reads or writes.
  struct DdrUse {
    uint32_t arg;
    uint64_t begin, end;
    bool writes;
    int column;
  };

  static constexpr uint32_t kAllColumns = (1u << kNumColumns) - 1;
  static constexpr size_t kNone = ~size_t(0);

  /// Add a command for `column`.  One bound to the previous command, or in a
  /// force_one_page group, goes with it.
  template <typename Cmd, typename... Args>
  void add(kind k, int column, Args &&...args) {
    if (!cmds_.empty() && cmds_.back()->binds_next()) {
      column = cols_.back();
      if (kinds_.back() == kind::raw)
        k = kind::raw;
    }
    if (group_open())
      k = kind::raw;
    if (k != kind::raw && column >= 0 && column < kNumColumns)
      last_of_column_[column] = cmds_.size();
    cmds_.push_back(std::make_unique<Cmd>(std::forward<Args>(args)...));
    cols_.push_back(column);
    kinds_.push_back(k);
    ++version_;
  }

  static int column_of(uint32_t address) {
    return (int)(address >> kColumnShift);
  }

  void check_transfer(const ShimTransfer &t) const {
    if (t.column < 0 || t.column >= kNumColumns)
      throw std::out_of_range("transfer names column " +
                              std::to_string(t.column) +
                              ", outside the partition");
    if (t.repeat_count > 0xfff)
      throw std::invalid_argument("repeat_count " + std::to_string(t.repeat_count) +
                                  " is past the queue's 12-bit field");
    // Two in-flight transfers on one shim sharing a bd_id overwrite each
    // other's descriptor -- an intermittent wrong answer, so refuse it here.
    // A control channel's BDs are its own, so they clash only with each other.
    auto same_pool = [&](const ShimTransfer &o) {
      if ((o.direction == CTRL_MM2S) != (t.direction == CTRL_MM2S))
        return false;
      return t.direction != CTRL_MM2S || o.channel == t.channel;
    };
    for (const InFlight &other : in_flight_)
      if (other.t.column == t.column && other.t.bd_id == t.bd_id &&
          same_pool(other.t))
        throw std::invalid_argument(
            "two transfers on column " + std::to_string(t.column) +
            " share bd_id " + std::to_string(t.bd_id) +
            " and the first is not waited for");
  }

  /// A transfer that shares bytes of an argument with an earlier one on
  /// another column, either of them writing, waits for that column so far.
  void note_hazards(const ShimTransfer &t) {
    uint64_t span = 1; // elements, from the first to one past the last
    if (is_contiguous(t)) {
      for (uint32_t s : t.sizes)
        span *= s ? s : 1;
    } else {
      for (int d = 0; d < 4; ++d)
        span += (uint64_t)((t.sizes[d] ? t.sizes[d] : 1) - 1) *
                (d == 3 ? 1 : t.strides[d]);
    }
    DdrUse u;
    u.arg = t.arg_index;
    u.begin = (uint64_t)t.offset_elements * t.element_bits / 8;
    u.end = u.begin + (span * t.element_bits + 7) / 8;
    u.writes = t.direction == S2MM;
    u.column = t.column;

    // An edge to where this column's last one went is implied already.
    size_t *edged = edged_[t.column];
    for (const DdrUse &o : ddr_uses_)
      if (o.column != t.column &&
          edged[o.column] != last_of_column_[o.column] + 1 && o.arg == u.arg &&
          (o.writes || u.writes) && o.begin < u.end && u.begin < o.end) {
        edged[o.column] = last_of_column_[o.column] + 1;
        hazards_.push_back(Hazard{cmds_.size(), last_of_column_[o.column]});
      }
    ddr_uses_.push_back(u);
  }

  /// A wait frees the oldest transfer on its channel: tokens arrive in order.
  /// Returns that transfer's push, or kNone.
  size_t retire(const ShimTransfer &t) {
    auto same_channel = [&](const InFlight &o) {
      return o.t.column == t.column && o.t.channel == t.channel &&
             o.t.direction == t.direction;
    };
    auto it = std::find_if(in_flight_.begin(), in_flight_.end(), same_channel);
    if (it == in_flight_.end())
      return kNone;
    const size_t push = it->push;
    in_flight_.erase(it);
    return push;
  }

  /// Retire `t` with no wait.  The waits written since its push are what
  /// finished it, so its column's later commands follow theirs.
  void assume_done(const ShimTransfer &t) {
    const size_t push = retire(t);
    if (push == kNone)
      return;
    uint32_t mask = 0;
    for (auto w = waits_.rbegin(); w != waits_.rend() && w->at > push; ++w)
      mask |= 1u << cols_[w->at];
    if (mask & ~(1u << t.column))
      fences_.push_back(Fence{cmds_.size(), mask, 1u << t.column});
    ++version_;
  }

  static int emit_load(cert::Program &p, int job_id, const PdiSection &s) {
    cert::begin_page(p);
    cert::begin_job(p, job_id++);
    cert::load_pdi(p, s.id, s.label);
    cert::end_job(p);
    cert::end_page(p);
    return job_id;
  }

  /// The units of cmds_[from, to) in emission order (the top of this file).
  /// `emitted` holds each command's place in that order, across calls.
  std::vector<Unit> schedule(size_t from, size_t to,
                             std::vector<int64_t> &emitted) const {
    std::vector<Unit> units;
    for (size_t i = from; i < to; i = units.back().last + 1)
      units.push_back(Unit{i, unit_last(i, to)});
    std::vector<Unit> out;
    out.reserve(units.size());
    auto emit = [&](const Unit &u) {
      for (size_t j = u.first; j <= u.last; ++j)
        emitted[j] = (int64_t)(from + out.size());
      out.push_back(u);
    };
    if (!reorder_) {
      for (const Unit &u : units)
        emit(u);
      return out;
    }

    // A raw command or a fence on every column cuts the run into segments.
    auto fence = std::lower_bound(
        fences_.begin(), fences_.end(), from,
        [](const Fence &f, size_t at) { return f.at <= at; });
    size_t seg = 0;
    for (size_t i = 0; i <= units.size(); ++i) {
      bool cut = i == units.size();
      for (; !cut && fence != fences_.end() && fence->at <= units[i].first;
           ++fence)
        cut |= fence->before == kAllColumns && fence->after == kAllColumns;
      const bool raw = !cut && kinds_[units[i].first] == kind::raw;
      if (!cut && !raw)
        continue;
      schedule_segment(units, seg, i, emitted, emit);
      if (raw)
        emit(units[i]);
      seg = raw ? i + 1 : i;
    }
    return out;
  }

  /// units[from, to), none raw: each column's in order, the columns
  /// interleaved.
  template <typename Emit>
  void schedule_segment(const std::vector<Unit> &units, size_t from, size_t to,
                        const std::vector<int64_t> &emitted, Emit &emit) const {
    std::vector<size_t> queue[kNumColumns];
    for (size_t i = from; i < to; ++i)
      queue[cols_[units[i].first]].push_back(i);
    size_t head[kNumColumns] = {};
    const size_t seg_first = from < to ? units[from].first : 0;

    auto pending = [&](int c) { return head[c] < queue[c].size(); };
    auto is_wait = [&](size_t i) { return kinds_[units[i].first] == kind::wait; };
    // last_push[c][j]: the last of queue[c][0..j] that is not a wait, or -1.
    std::vector<int64_t> last_push[kNumColumns];
    for (int c = 0; c < kNumColumns; ++c) {
      int64_t last = -1;
      for (size_t j = 0; j < queue[c].size(); ++j)
        last_push[c].push_back(last = is_wait(queue[c][j]) ? last : (int64_t)j);
    }
    auto wait_of = [&](size_t at) {
      return std::lower_bound(waits_.begin(), waits_.end(), at,
                              [](const Wait &x, size_t a) { return x.at < a; });
    };
    auto ready = [&](int c) {
      const Unit &u = units[queue[c][head[c]]];
      // A wait: every other column's pushes since its transfer's are out.
      if (kinds_[u.first] == kind::wait) {
        const size_t push = wait_of(u.first)->push;
        for (int o = 0; o < kNumColumns; ++o) {
          if (o == c || !pending(o))
            continue;
          auto before = std::lower_bound(
              queue[o].begin(), queue[o].end(), u.first,
              [&](size_t i, size_t at) { return units[i].first < at; });
          if (before == queue[o].begin())
            continue;
          const int64_t j = last_push[o][before - queue[o].begin() - 1];
          if (j >= (int64_t)head[o] &&
              (push == kNone || units[queue[o][j]].first > push))
            return false;
        }
      }
      auto h = std::lower_bound(
          hazards_.begin(), hazards_.end(), u.first,
          [](const Hazard &x, size_t at) { return x.at < at; });
      for (; h != hazards_.end() && h->at <= u.last; ++h)
        if (emitted[h->pred] < 0)
          return false;
      // Fences since this column's previous unit.
      const size_t prev =
          head[c] > 0 ? units[queue[c][head[c] - 1]].last + 1 : seg_first;
      auto f = std::lower_bound(
          fences_.begin(), fences_.end(), prev,
          [](const Fence &x, size_t at) { return x.at < at; });
      for (; f != fences_.end() && f->at <= u.first; ++f) {
        if (!(f->after & (1u << c)))
          continue;
        for (int o = 0; o < kNumColumns; ++o)
          if (o != c && (f->before & (1u << o)) && pending(o) &&
              units[queue[o][head[o]]].first < f->at)
            return false;
      }
      return true;
    };

    for (size_t left = to - from; left > 0;) {
      // Every ready push and BD write, one unit per column a round.
      for (bool any = true; any;) {
        any = false;
        for (int c = 0; c < kNumColumns; ++c)
          if (pending(c) && !is_wait(queue[c][head[c]]) && ready(c)) {
            emit(units[queue[c][head[c]++]]);
            --left;
            any = true;
          }
      }
      if (left == 0)
        break;
      // Then the wait whose transfer went out first: likely done already.
      int best = -1;
      int64_t best_key = 0;
      for (int c = 0; c < kNumColumns; ++c) {
        if (!pending(c) || !is_wait(queue[c][head[c]]) || !ready(c))
          continue;
        const size_t push = wait_of(units[queue[c][head[c]]].first)->push;
        const int64_t key = push == kNone ? -1 : emitted[push];
        if (best < 0 || key < best_key) {
          best = c;
          best_key = key;
        }
      }
      if (best < 0)
        throw std::logic_error("column scheduler: no unit is ready");
      emit(units[queue[best][head[best]++]]);
      --left;
    }
  }

  /// `units` in order, as one page or several if they overflow 8 KB.
  int emit_command_pages(cert::Program &p, int job_id,
                         const std::vector<Unit> &units) const {
    std::vector<const npu_cmd *> page;
    size_t used = 0;

    auto flush = [&]() {
      if (page.empty())
        return;
      cert::begin_page(p);
      cert::begin_job(p, job_id++);
      for (const npu_cmd *cmd : page)
        cmd->to_cert(p);
      cert::end_job(p);
      cert::end_page(p);
      page.clear();
      used = 0;
    };

    for (const Unit &u : units) {
      size_t bytes = 0;
      for (size_t j = u.first; j <= u.last; ++j)
        bytes += cmds_[j]->cert_bytes();
      if (bytes > cert::job_budget())
        throw std::length_error(
            "one unit of commands needs " + std::to_string(bytes) +
            " bytes and a page holds " + std::to_string(cert::job_budget()) +
            ": it cannot be split");
      if (!page.empty() && used + bytes > cert::job_budget())
        flush();
      for (size_t j = u.first; j <= u.last; ++j)
        page.push_back(cmds_[j].get());
      used += bytes;
    }
    flush();
    return job_id;
  }

  std::vector<std::unique_ptr<npu_cmd>> cmds_;
  std::vector<int> cols_;   ///< the column cmds_[i] acts on
  std::vector<kind> kinds_; ///< what cmds_[i] is to the scheduler
  std::vector<Fence> fences_;
  std::vector<Wait> waits_;
  std::vector<Hazard> hazards_;
  std::vector<PdiLoad> loads_;
  std::vector<ArgBinding> bindings_;
  /// Transfers queued since the last load and not yet waited for.
  std::vector<InFlight> in_flight_;
  /// Every transfer's DDR bytes since the last load.
  std::vector<DdrUse> ddr_uses_;
  size_t last_of_column_[kNumColumns] = {};
  /// One past the command each column's last hazard edge to each other
  /// column named; 0 for none.
  size_t edged_[kNumColumns][kNumColumns] = {};
  /// force_one_page groups: first command -> one past the last.
  std::map<size_t, size_t> groups_;
  size_t group_begin_ = kNoGroup;
  /// r0..r7 an npu_read32 has loaded in the open group.
  uint32_t loaded_regs_ = 0;
  unsigned next_data_index_ = 0;
  unsigned arg_count_ = 0;
  uint64_t version_ = 0;
  bool reorder_ = true;
};
