//===- ops.hpp - the ops of a CERT control program --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The ops that the core of the uC runs: opcodes, sizes, one struct per op.
// See cert.hpp for the glossary.
//
// BD FORMAT  (spec Table 8-7, pp.394-395)
//   bits [14:0]    length, in words
//   bit  16        next_BD: 1 = the next 16 B is the next BD of the chain
//   bit  17        external: 0 = the destination is in the AIE array
//   bit  18        local_relative: 1 = the source is relative to this BD
//   bits [47:32]   local_ptr: the source, as the distance from the BD
//   bits [120:64]  remote_ptr: the destination, an array address
//   aiebu writes 5 (next_BD and local_relative) or 4 (local_relative) in bits
//   [31:16]. The source is relative. Therefore a BD and its block must be in
//   the same page.
//
// PATCH  (APPLY_OFFSET_57)
//   A shim BD holds the address of a host buffer. The address is known only
//   when the kernel starts. Therefore the block of a shim BD holds a
//   placeholder.
//     APPLY_OFFSET_57 @blk, 1, arg   Mark the block. Name the kernel argument.
//     uC_DMA_WRITE_DES_SYNC @chain   Copy the block to the BD registers of the
//                                    shim tile.
//   aiebu writes one relocation for each APPLY_OFFSET_57. XRT patches the block
//   at launch. The patch op and the copy op must be in the same page, because
//   each page has its own copy of the block. Writer::spread puts both ops
//   of a patched copy in one Bundle.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

namespace cert {

/// The ops of this library, by opcode.
///   START_JOB, END_JOB      Start and end of a job.
///   EOF                     End of the text of a page. aiebu writes it.
///   WRITE_32                The core writes one register.
///   MASK_WRITE_32           The core writes the masked bits of one register.
///   WAIT_TCTS               The core waits for task-complete tokens and
///                           consumes them. A second wait for the same
///                           token hangs.
///   uC_DMA_WRITE_DES_SYNC   The core gives a chain to the DMA and waits until
///                           the DMA is done.
///   APPLY_OFFSET_57         Marks a block for a patch (see PATCH). It is not
///                           an Op: the printer writes it for each patched Bd
///                           of a DesSync.
///   REMOTE_BARRIER          The uC waits until every uC of the mask has
///                           reached the barrier of the same id (rb0..rb6).
///   READ_32                 The core reads one register into $r<n>.
///   WRITE_32_D              The core writes $r<n> to one register.
///   MASK_POLL_32            The core reads one register again and again
///                           until (read & mask) == value. Only this job
///                           waits.
///   NOP                     The uC does nothing. A job of one NOP gives an
///                           idle uC work (program.hpp fill_idle).
///
/// REGISTERS  (aiebu isa-spec.yaml aie2ps, READ_32 / WRITE_32_D)
///   $r0..$r7 are local to a job (one page). The ops that set and use one
///   must be in one Bundle (verify V8): a Bundle is never split.
enum class Opcode : uint8_t {
  start_job = 0x00,
  mask_write_32 = 0x03,
  write_32 = 0x05,
  wait_tcts = 0x06,
  end_job = 0x07,
  uc_dma_write_des_sync = 0x09,
  write_32_d = 0x0b,
  read_32 = 0x0c,
  apply_offset_57 = 0x0e,
  remote_barrier = 0x12,
  mask_poll_32 = 0x14,
  nop = 0x16,
  eof = 0xff,
};

/// Size of an op in the text of a page, in bytes (aiebu ISA_OPSIZE_*).
/// The one size table of this library.
inline size_t op_size(Opcode code) {
  switch (code) {
  case Opcode::start_job:             return 8;
  case Opcode::mask_write_32:         return 16;
  case Opcode::write_32:              return 12;
  case Opcode::wait_tcts:             return 8;
  case Opcode::end_job:               return 4;
  case Opcode::uc_dma_write_des_sync: return 4;
  case Opcode::write_32_d:            return 12; // MEASURED: aiebu-asm -t aie4,
  case Opcode::read_32:               return 8;  // one pair adds 20 B
  case Opcode::apply_offset_57:       return 8;
  case Opcode::remote_barrier:        return 8;
  case Opcode::mask_poll_32:          return 16; // pad16, address, mask, value
  case Opcode::nop:                   return 4;  // cert firmware dpu/isa_stubs.h ISA_OPSIZE_NOP
  case Opcode::eof:                   return 4;
  }
  throw std::runtime_error("cert: no size for opcode");
}

/// The ops of a job, one struct per opcode. Fields are in assembly order.
/// START_JOB, END_JOB and EOF are not ops of a Job: the printer (elf.hpp)
/// writes START_JOB <index + 1> and END_JOB around each job; aiebu writes EOF.
///
/// Each op has:
///   kCode          its opcode.
///   bytes()        its bytes in a page: its text and its data (not the page).
/// The ops are plain aggregates with no base class, so that Write32{addr,
/// value} works and Op can be a std::variant.
struct Write32 {
  static constexpr Opcode kCode = Opcode::write_32;
  uint32_t addr = 0, value = 0;
  size_t bytes() const { return op_size(kCode); }
};
struct MaskWrite32 {
  static constexpr Opcode kCode = Opcode::mask_write_32;
  uint32_t addr = 0, mask = 0, value = 0;
  size_t bytes() const { return op_size(kCode); }
};
struct WaitTcts {
  static constexpr Opcode kCode = Opcode::wait_tcts;
  uint32_t tile = 0, actor = 0, count = 0; ///< count = target count
  size_t bytes() const { return op_size(kCode); }
};
/// READ_32 $r<reg>, addr: read the register `addr` into $r<reg> (reg 0..7).
struct Read32 {
  static constexpr Opcode kCode = Opcode::read_32;
  uint32_t reg = 0, addr = 0;
  size_t bytes() const { return op_size(kCode); }
};
/// WRITE_32_D 2, addr, reg: write $r<reg> to the register `addr`.
/// Flags: bit 0 = the address is a register, bit 1 = the value is a register.
/// The aiebu aie2ps isa-spec table says the inverse; it is wrong. MEASURED on
/// the device: mlir-aie/test/npu-xrt/npu3_cert_read_write32d. Flags 1 makes
/// the uC read the address as a register number and hang (CTRL_HANG).
struct Write32D {
  static constexpr Opcode kCode = Opcode::write_32_d;
  static constexpr uint8_t kFlags = 2; ///< address immediate, value in $r<reg>
  uint32_t addr = 0, reg = 0;
  size_t bytes() const { return op_size(kCode); }
};
/// One uC-DMA BD of a chain: copy `words` to the array address `dst`. If
/// `patch_arg` is set, the block holds a shim BD: the printer writes
/// APPLY_OFFSET_57 @blk, 1, arg before the op of the chain, and XRT patches
/// the block with the address of that kernel argument at launch (see PATCH).
/// Used by DesSync, and later by the async op (UC_DMA_WRITE_DES) too.
struct UcDmaBd {
  uint32_t dst = 0;
  std::vector<uint32_t> words;
  std::optional<uint32_t> patch_arg;

  /// Size of one uC-BD (spec 8.2.4, Table 8-7 "uC-BD format (16B)", p.395).
  static constexpr size_t kSize = 16;

  /// The BD, its block of words, and APPLY_OFFSET_57 if patched.
  size_t bytes() const {
    return kSize + sizeof(uint32_t) * words.size() + (patch_arg ? op_size(Opcode::apply_offset_57) : 0);
  }
};

/// uC_DMA_WRITE_DES_SYNC: give the chain `bds` to the DMA and wait. The DMA
/// runs the BDs in order. The op holds its own data: the printer names the
/// chain and the blocks (<prefix>_chn<N>, <prefix>_blk<N>).
struct DesSync {
  static constexpr Opcode kCode = Opcode::uc_dma_write_des_sync;

  std::vector<UcDmaBd> bds;

  /// DES_SYNC + the bytes of each BD.
  size_t bytes() const {
    size_t n = op_size(kCode);
    for (const UcDmaBd &bd : bds)
      n += bd.bytes();
    return n;
  }
};

// NOT USED (async copy; measured slower than DES_SYNC, see writer.hpp;
// aiebu isa-spec aie2ps):
//   UC_DMA_WRITE_DES $rH, @chain (0x01)  give the chain to the DMA, do not wait.
//   WAIT_UC_DMA $rH                      wait for that chain.
// $rH is local to a job, like the $r<n> of READ_32: both ops must be in one
// Bundle (aiecc AIECertVerify G-uchandle). Shape tried:
//   struct Des       { uint32_t handle; std::vector<UcDmaBd> bds; };
//   struct WaitUcDma { uint32_t handle; };
/// REMOTE_BARRIER $rb<id>, mask: wait for the uCs of `mask` (bit G = uC G).
/// The uC that runs it must be in `mask`. verify.hpp V5 checks the order.
struct RemoteBarrier {
  static constexpr Opcode kCode = Opcode::remote_barrier;
  uint32_t id = 0, mask = 0;
  size_t bytes() const { return op_size(kCode); }
};

/// MASK_POLL_32 addr, mask, value: read `addr` until (read & mask) == value
/// (aiebu isa-spec.yaml aie2ps, opcode 0x14). Each read is a new read, so a
/// poll on a Lock_Request acquire address (rt/detail.hpp lock_request_addr) tries
/// the acquire until it succeeds (bit 0 = 1).
struct MaskPoll32 {
  static constexpr Opcode kCode = Opcode::mask_poll_32;
  uint32_t addr = 0, mask = 0, value = 0;
  size_t bytes() const { return op_size(kCode); }
};

/// NOP: no effect. A job of one NOP gives a uC a control program, so the firmware gives it work.
struct Nop {
  static constexpr Opcode kCode = Opcode::nop;
  size_t bytes() const { return op_size(kCode); }
};

using Op = std::variant<Write32, MaskWrite32, WaitTcts, DesSync, RemoteBarrier, Read32, Write32D, MaskPoll32, Nop>;

/// Bytes of an op in a page: its text and its data.
inline size_t bytes(const Op &op) {
  return std::visit([](const auto &o) { return o.bytes(); }, op);
}

/// Builds a visitor from lambdas: std::visit(Overload{[](const Write32 &){}, ...}, op).
template <class... F> struct Overload : F... {
  using F::operator()...;
};
template <class... F> Overload(F...) -> Overload<F...>;

} // namespace cert
