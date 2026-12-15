//===- npu_sequence.hpp - what an app's runtime sequence calls ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// An op's runtime sequence: the calls of the Python runtime_sequence of a
// design, with the names of aiex.py, made by its kernel's seq_gen(seq, meta)
// from the op's metadata object (npu_metadata below) and written into the
// control code of every kernel that runs the app (npu_utils.hpp makes the
// kernels). Buffer `index` of a sequence is the index-th buffer the call
// gets (npu_runlist::add): the launch library's packet buffer, kernel argument
// 0, never shows here.
//
//   npu_rtp_write("name", index, value)     word `index` of RTP buffer `name`
//   set_lock_value / lock_acquire / lock_release ("name", value)
//   npu_dma_memcpy_nd({.metadata = channel, .bd_id = .., .mem = {buffer, 4}, ..})
//                                           write a shim BD (and push it unless .push = false)
//   npu_push_bd(channel, bd, token, repeat) start a written BD
//   npu_dma_wait(channel)                   take one task-complete token
//   npu_uc_bundle({uc_read32{..}, uc_write32_d{..}})   ops in one uC job ($r0..$r7 live in it)
//   npu_addr_to_addr(source, destination, words)       array words to array words, on the uC
//   rtp_write_bd_address("name", index, channel, bd)   a shim BD's DDR address into an RTP
//   npu_write32_chain({{address, value}, ..})          words as ONE uC DMA chain, with NO order among them
//   buffer_addr("name", index), shim_bd_addr(channel, bd, word), tile_addr(column, row, offset)   array addresses
//
// Implemented on the launch library's Rt (aie4-launchlib/launchlib/include/launch/rt): its README has
// the rules (one token a wait, the uC has no arithmetic, a buffer or lock name
// must be in the app's package).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/rt/actions.hpp"

#include <string>
#include <vector>

namespace npu_utils {

/// A shim DMA direction: dma_dir::mm2s (DDR to the array) or dma_dir::s2mm.
using dma_dir = launch::DmaDir;
/// A shim DMA channel {column, direction, channel}: an aie.shim_dma_allocation of the design.
using shim_channel = launch::ShimChannel;
/// A buffer of the call {index, element bytes}: offsets, sizes and strides count its elements.
using buffer_arg = launch::Arg;
/// The arguments of npu_dma_memcpy_nd: .metadata, .bd_id, .mem, .offsets, .sizes, .strides, .issue_token, .repeat_count, .push.
using dma_memcpy = launch::Memcpy;
/// The uC ops of npu_uc_bundle: READ_32 into $reg, WRITE_32 of a value, WRITE_32_D of $reg.
using uc_op = cert::Action;
using uc_read32 = cert::Read32;
using uc_write32 = cert::Write32;
using uc_write32_d = cert::Write32D;

namespace detail {
/// Kernel argument 0 is the launch library's packet buffer; a call's buffers follow it.
constexpr unsigned kPacketArg = 0, kFirstBufferArg = 1;
} // namespace detail

class npu_sequence {
public:
  explicit npu_sequence(launch::Rt &rt) : rt_(rt) {}

  void npu_write32(int column, int row, uint32_t offset, uint32_t value) { rt_.npu_write32(column, row, offset, value); }
  void npu_maskwrite32(int column, int row, uint32_t offset, uint32_t value, uint32_t mask) {
    rt_.npu_maskwrite32(column, row, offset, value, mask);
  }
  void npu_rtp_write(const std::string &name, uint32_t index, uint32_t value) { rt_.npu_rtp_write(name, index, value); }
  void set_lock_value(const std::string &name, uint32_t value) { rt_.set_lock_value(name, value); }
  /// Wait until lock `name` >= value, then subtract value (the uC polls; only this job waits).
  void lock_acquire(const std::string &name, int value) { rt_.lock_acquire(name, value); }
  void lock_release(const std::string &name, int value) { rt_.lock_release(name, value); }

  /// The array address of word `index` of buffer `name` (words index .. index + words - 1 checked).
  uint32_t buffer_addr(const std::string &name, uint32_t index, uint32_t words = 1) const {
    return rt_.buffer_addr(name, index, words);
  }
  /// The array address of word `word` of shim BD `bd` of `channel` (0 address high, 1 address low, 2 length ...).
  static uint32_t shim_bd_addr(const shim_channel &channel, uint32_t bd, uint32_t word = 0) {
    return launch::Rt::shim_bd_addr(channel, bd, word);
  }
  /// The array address of register or memory `offset` of tile (column, row) (the address of npu_write32).
  static uint32_t tile_addr(int column, int row, uint32_t offset) { return launch::Tile(column, row).addr(offset); }
  /// Write `words` as one uC DMA chain: fewer bytes than one npu_write32 a word. The words have no order;
  /// a word that must come after another goes in a later call.
  void npu_write32_chain(const std::vector<uc_write32> &words) { rt_.npu_write32_chain(words); }

  /// `ops` in one uC job: a uc_read32 into $rN and the uc_write32_d of $rN must be in one call.
  void npu_uc_bundle(const std::vector<uc_op> &ops) { rt_.npu_uc_bundle(ops); }
  /// `repeat_count`: the BD runs repeat_count + 1 times (0: once).
  void npu_push_bd(const shim_channel &channel, uint32_t bd, bool issue_token = false, uint32_t repeat_count = 0) {
    rt_.npu_push_bd(channel, bd, issue_token, repeat_count);
  }
  /// Write the BD of `transfer` (`.mem` a buffer of the call); push it unless `.push` is false.
  void npu_dma_memcpy_nd(dma_memcpy transfer) {
    transfer.mem = buffer_arg{detail::kFirstBufferArg + transfer.mem.index, transfer.mem.elem_bytes};
    rt_.npu_dma_memcpy_nd(transfer);
  }
  /// Take one task-complete token of `channel`: a second wait for one token hangs.
  void npu_dma_wait(const shim_channel &channel) { rt_.npu_dma_wait(channel); }

  /// The uC split of the next actions (launch::Rt::uc): uc_<g>, or per_column.
  void uc(cert::UcSplit s) { rt_.uc(s); }
  /// REMOTE_BARRIER `id` (rb4..rb6) on each uC of `mask` (bit G = uC G).
  void barrier(cert::Barrier id, uint32_t mask) { rt_.barrier(id, mask); }

  /// Copy `words` words from array address `source` to `destination` on the uC (READ_32 then
  /// WRITE_32_D, 8 words a job). Wait for the source words first (lock_acquire).
  void npu_addr_to_addr(uint32_t source, uint32_t destination, uint32_t words) {
    launch::actions::npu_addr_to_addr(rt_, source, destination, words);
  }
  /// The DDR address of shim BD `bd` of `channel` (written before with .push = false, so XRT
  /// patched it) into words index (low) and index + 1 (high) of buffer `name`: a core can then
  /// compute BD addresses from it.
  void rtp_write_bd_address(const std::string &name, uint32_t index, const shim_channel &channel, uint32_t bd) {
    launch::actions::rtp_write_bd_address(rt_, name, index, channel, bd);
  }

private:
  launch::Rt &rt_;
};

/// What an op's runtime sequence needs (shapes, buffers), and how to write it.
/// Every op has its own metadata class, derived from this one: it names the
/// array program the op runs on and its kernel's sequence generator,
/// seq_gen(seq, meta), which gets the metadata object itself as `meta`
/// (metadata_cast<the class>(meta) reads it back). npu_app_manager::create_app
/// takes one metadata object an app.
class npu_metadata {
public:
  using generator = void (*)(npu_sequence &seq, void *meta);
  npu_metadata(std::string program, generator seq_gen) : program(std::move(program)), seq_gen(seq_gen) {}
  virtual ~npu_metadata() = default;

  std::string program; // the array program it runs on: "<op>/<program>" under the package root
  generator seq_gen;   // writes the op's runtime sequence from this metadata
  // A call right after a call of the same program (both apps with rerun) runs only its sequence: no
  // reset, no state load. Set it only for a program whose cores never leave their loop and whose
  // tile DMA chains are rings that a call leaves where the next one starts (no once-only BD, as
  // rms's weight BD: a rerun of rms hangs), and only for a non-empty sequence. Off: such a call is a
  // warm kernel on the program's own bank (reset + state, no PM write).
  bool rerun = false;
};

/// The metadata object a seq_gen gets as `meta`, as its own class.
template <typename Metadata> const Metadata &metadata_cast(void *meta) {
  return *static_cast<const Metadata *>(static_cast<npu_metadata *>(meta));
}

/// An op that only switches to its program: no runtime sequence (overhead tests).
class empty_metadata : public npu_metadata {
public:
  explicit empty_metadata(std::string program) : npu_metadata(std::move(program), seq_gen) {}
  static void seq_gen(npu_sequence &, void *) {}
};

} // namespace npu_utils
