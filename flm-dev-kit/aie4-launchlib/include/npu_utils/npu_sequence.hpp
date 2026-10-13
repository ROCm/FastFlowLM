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
// Commands run in the order they are written, as in an IRON runtime
// sequence.  Queue every transfer before waiting on any, or they run one at
// a time; anything that must follow a transfer goes after its wait.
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
};

/// Where npu_dma_queue_by_ctrl_packets finds its packets: control channel,
/// its first of two BDs, kernel argument and word offset.
struct CtrlPacketSource {
  int channel = 0;
  uint32_t bd_id = 0;
  uint32_t arg_index = 0;
  uint32_t offset_words = 0;
};

/// Where a kernel-local argument lands when stages share one argument list:
/// the dispatch argument and a byte offset into it.
struct ArgBinding {
  uint32_t arg = 0;
  uint64_t byte_offset = 0;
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
    ++version_;
  }

  /// Bind the argument indices of the transfers that follow: a kernel's arg i
  /// becomes `bindings[i]`.  Lets several kernels, each written against its
  /// own argument list, share one dispatch's buffers.  Empty: no remapping.
  void bind_args(std::vector<ArgBinding> bindings) {
    bindings_ = std::move(bindings);
  }

  /// Queue one DDR<->array transfer.  Does not wait -- see npu_dma_wait.
  void npu_dma_memcpy_nd(const ShimTransfer &t) {
    npu_dma_write_bd(t);
    add<npu_write_cmd>(shim_dma_queue_address(t.column, t.channel, t.direction),
                       queue_command(t.bd_id, /*repeat_count=*/0, t.issue_token));
  }

  /// npu_dma_memcpy_nd without the push: something else starts the BD.
  void npu_dma_write_bd(const ShimTransfer &kt) {
    const ShimTransfer t = bound(kt);
    check_transfer(t);
    const unsigned index = next_data_index_++;

    // Patch the template's address first: the block write copies those words.
    add<npu_ddr_cmd>(index, (uint16_t)t.arg_index);
    add<npu_dma_block_cmd>(index, t);

    // The token goes to the controller of the transfer's column (the design's
    // controller_id).  A wrong one never arrives and the dispatch times out.
    add<npu_maskwrite_cmd>(
        shim_dma_control_address(t.column, t.channel, t.direction),
        kControllerIdMask, (uint32_t)t.column << kControllerIdShift);

    arg_count_ = std::max(arg_count_, t.arg_index + 1u);
    in_flight_.push_back(t);
  }

  /// Write `t`'s BD; shim_offset_queue_packets words at `src` offset and push
  /// it.  Waits for the packets, not for `t`: queue other transfers first.
  void npu_dma_queue_by_ctrl_packets(const ShimTransfer &t,
                                     const CtrlPacketSource &src) {
    npu_dma_write_bd(t);

    // One BD per packet: only the end of a BD ends a packet.
    ShimTransfer offset;
    offset.column = t.column;
    offset.channel = src.channel;
    offset.direction = CTRL_MM2S;
    offset.bd_id = src.bd_id;
    offset.sizes = {1, 1, 1, kOffsetPacketWords};
    offset.offset_elements = src.offset_words;
    offset.arg_index = src.arg_index;
    ShimTransfer queue = offset;
    queue.bd_id = src.bd_id + 1;
    queue.sizes = {1, 1, 1, kQueuePacketWords};
    queue.offset_elements = src.offset_words + kOffsetPacketWords;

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
    add<npu_wait_cmd>(t.column, t.channel, t.direction);
    retire(t);
  }

  /// Forget the oldest in-flight transfer on `t`'s channel without waiting:
  /// for a BD pushed with no token whose end another wait already covers.
  void npu_dma_done(const ShimTransfer &t) { retire(t); }

  /// Raw register writes.  Value before mask, as in FastFlowLM.
  void npu_write32(uint32_t address, uint32_t value) {
    add<npu_write_cmd>(address, value);
  }

  void npu_maskwrite(uint32_t address, uint32_t value, uint32_t mask) {
    add<npu_maskwrite_cmd>(address, mask, value);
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
    add<npu_read_cmd>(address, reg);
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
    add<npu_write_reg_cmd>(address, reg);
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

    int job_id = first_job_id;
    size_t done = 0; // commands emitted so far
    for (size_t i = 0; i < loads_.size(); ++i) {
      if (loads_[i].at > done)
        job_id = emit_command_pages(p, job_id, done, loads_[i].at);
      job_id = emit_load(p, job_id, sections[i]);
      done = loads_[i].at;
    }
    if (done < cmds_.size())
      job_id = emit_command_pages(p, job_id, done, cmds_.size());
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

  template <typename Cmd, typename... Args> void add(Args &&...args) {
    cmds_.push_back(std::make_unique<Cmd>(std::forward<Args>(args)...));
    ++version_;
  }

  void check_transfer(const ShimTransfer &t) const {
    if (t.column < 0 || t.column >= kNumColumns)
      throw std::out_of_range("transfer names column " +
                              std::to_string(t.column) +
                              ", outside the partition");
    // Two in-flight transfers on one shim sharing a bd_id overwrite each
    // other's descriptor -- an intermittent wrong answer, so refuse it here.
    // A control channel's BDs are its own, so they clash only with each other.
    auto same_pool = [&](const ShimTransfer &o) {
      if ((o.direction == CTRL_MM2S) != (t.direction == CTRL_MM2S))
        return false;
      return t.direction != CTRL_MM2S || o.channel == t.channel;
    };
    for (const ShimTransfer &other : in_flight_)
      if (other.column == t.column && other.bd_id == t.bd_id && same_pool(other))
        throw std::invalid_argument(
            "two transfers on column " + std::to_string(t.column) +
            " share bd_id " + std::to_string(t.bd_id) +
            " and the first is not waited for");
  }

  /// A wait frees the oldest transfer on its channel: tokens arrive in order.
  void retire(const ShimTransfer &t) {
    auto same_channel = [&](const ShimTransfer &o) {
      return o.column == t.column && o.channel == t.channel &&
             o.direction == t.direction;
    };
    auto it = std::find_if(in_flight_.begin(), in_flight_.end(), same_channel);
    if (it != in_flight_.end())
      in_flight_.erase(it);
  }

  static int emit_load(cert::Program &p, int job_id, const PdiSection &s) {
    cert::begin_page(p);
    cert::begin_job(p, job_id++);
    cert::load_pdi(p, s.id, s.label);
    cert::end_job(p);
    cert::end_page(p);
    return job_id;
  }

  /// cmds_[from, to) in call order, as one page or several if they overflow
  /// 8 KB.
  int emit_command_pages(cert::Program &p, int job_id, size_t from,
                         size_t to) const {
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

    for (size_t i = from; i < to; ++i) {
      const size_t last = unit_last(i, to);
      size_t bytes = 0;
      for (size_t j = i; j <= last; ++j)
        bytes += cmds_[j]->cert_bytes();
      if (bytes > cert::job_budget())
        throw std::length_error(
            "one unit of commands needs " + std::to_string(bytes) +
            " bytes and a page holds " + std::to_string(cert::job_budget()) +
            ": it cannot be split");
      if (!page.empty() && used + bytes > cert::job_budget())
        flush();
      for (size_t j = i; j <= last; ++j)
        page.push_back(cmds_[j].get());
      used += bytes;
      i = last;
    }
    flush();
    return job_id;
  }

  std::vector<std::unique_ptr<npu_cmd>> cmds_;
  std::vector<PdiLoad> loads_;
  std::vector<ArgBinding> bindings_;
  /// Transfers queued since the last load and not yet waited for.
  std::vector<ShimTransfer> in_flight_;
  /// force_one_page groups: first command -> one past the last.
  std::map<size_t, size_t> groups_;
  size_t group_begin_ = kNoGroup;
  /// r0..r7 an npu_read32 has loaded in the open group.
  uint32_t loaded_regs_ = 0;
  unsigned next_data_index_ = 0;
  unsigned arg_count_ = 0;
  uint64_t version_ = 0;
};
