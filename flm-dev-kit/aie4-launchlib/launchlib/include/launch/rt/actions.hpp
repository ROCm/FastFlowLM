//===- actions.hpp - reusable actions of a runtime sequence ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Actions that a runtime sequence calls, built ONLY from the public calls of
// `launch::Rt` (rt.hpp): free functions, not members, so Rt stays small and a
// new action does not change rt.hpp.
//
//   rt.hpp      Rt: the calls named after the Python ones + the generic calls
//   actions.hpp reusable actions made of those calls  (this file)
//   detail.hpp  private internals of Rt; a sequence never calls them
//
// An action that only one design needs can stay in that design's sequence;
// move it here when a second design needs it or when it needs a test
// (tests/test_rt.cpp).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/rt/rt.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace launch::actions {

/// Who copies the words of `npu_addr_to_addr`.
///   uc_core  READ_32 loads the word into a uC register $rN at run time,
///            WRITE_32_D writes $rN out: any array address (tile or mem tile
///            buffer, register) to any array address.
///   uc_dma   NOT VALID FOR NOW (npu_addr_to_addr throws). A copy needs a read
///            of the source at run time; the control code cannot make the
///            uC-DMA do one:
///            - The uC-DMA has two directions (AIE4 arch spec v1.6 §8.2.3
///              p.392): DM2MM (uC data memory -> array) and MM2DM (array ->
///              uC data memory).
///            - The DM2MM ops UC_DMA_WRITE_DES (0x01), WAIT_UC_DMA (0x02) and
///              UC_DMA_WRITE_DES_SYNC (0x09) send words from the control code
///              (`UC_DMA_BD ..., @label`): constants fixed when the ELF is
///              built, not the words that a core writes at run time.
///            - The only op on MM2DM is UC_DMA_MASK_POLL_EXT (0x22): it reads an
///              address outside the array (NoC) and waits until
///              (read & mask) == value. It keeps no data, so nothing to send.
///            (aiebu isa-spec aie2ps; /opt/xilinx/xrt/lib/libaiebu.a of XRT 2.27
///            has the same ops.) It becomes valid if the control code gets an
///            MM2DM op that stores the read words in uC data memory (then a
///            DM2MM sends them), or a DM2MM BD with an array source address.
enum class CopyBy { uc_core, uc_dma };

/// Copy `words` 32-bit words from array address `src` to array address `dst`
/// (both word aligned): a buffer of a core or mem tile, or a register (a shim
/// BD word, a queue ...). Build the addresses with `rt.buffer_addr` and
/// `Rt::shim_bd_addr` (or any tile address). Wait for the source words first
/// (rt.lock_acquire). CopyBy::uc_core: READ_32 x n, then WRITE_32_D x n, in
/// one `rt.npu_uc_bundle` (the registers $r0..$r7 live in one job), so n <= 8
/// per Bundle; a longer copy is cut in Bundles of 8. CopyBy::uc_dma throws.
inline void npu_addr_to_addr(Rt &rt, uint32_t src, uint32_t dst, uint32_t words, CopyBy by = CopyBy::uc_core) {
  if (by == CopyBy::uc_dma)
    throw std::invalid_argument("npu_addr_to_addr: CopyBy::uc_dma cannot read an array address (no uC-DMA read op)");
  if (words < 1)
    throw std::invalid_argument("npu_addr_to_addr: 0 words");
  if ((src | dst) & 3)
    throw std::invalid_argument(std::format("npu_addr_to_addr: 0x{:x} -> 0x{:x} is not word aligned", src, dst));
  constexpr uint32_t kRegs = 8; // $r0..$r7
  for (uint32_t done = 0; done < words; done += kRegs) {
    const uint32_t n = std::min(kRegs, words - done);
    std::vector<cert::Action> ops;
    for (uint32_t i = 0; i < n; ++i)
      ops.push_back(cert::Read32{i, src + 4 * (done + i)});
    for (uint32_t i = 0; i < n; ++i)
      ops.push_back(cert::Write32D{dst + 4 * (done + i), i});
    rt.npu_uc_bundle(ops);
  }
}

/// Copy the DDR address of shim BD `bd_id` of channel `ch` to words `index`
/// (BD word 1, address low) and `index + 1` (BD word 0, address high bits
/// 24:0, with AxUSER and KeyIdx above) of the buffer `name`. The BD must be
/// written before with `.push = false`, so XRT patched the kernel argument
/// address in it. A core can then change the address and write the BD back
/// with a control packet. One `rt.npu_uc_bundle`: a READ_32 $rN and the
/// WRITE_32_D that uses $rN must be in one Bundle (one job). Not one
/// npu_addr_to_addr: the words swap order.
inline void rtp_write_bd_address(Rt &rt, const std::string &name, uint32_t index, ShimChannel ch, uint32_t bd_id) {
  const uint32_t rtp = rt.buffer_addr(name, index, 2);
  rt.npu_uc_bundle({cert::Read32{0, Rt::shim_bd_addr(ch, bd_id, 1)}, cert::Read32{1, Rt::shim_bd_addr(ch, bd_id, 0)},
                    cert::Write32D{rtp, 0}, cert::Write32D{rtp + 4, 1}});
}

} // namespace launch::actions
