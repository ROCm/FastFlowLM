//===- axi.hpp - AXI attributes of the DDR access of a shim BD ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Three fields of a shim BD tag each AXI-MM transfer of the DMA to DDR. They
// change no data and no BD length: they are hints for the memory system.
//
//   field          BD word, bits   drives            reset
//   AxCache        7  [31:28]      AxCACHE[3:0]      0
//   Data_Reuse     6  [23:22]      AxUSER[21:20]     0
//   IO_Coherence   8  [9]          AxUSER[22]        0
//
// (AIE4 arch spec v1.6 §7.4.4.11 p.348 and Table 8-7 p.393-395; registers
// DMA_BDn_6, _7, _8 of aie4_noc_module.) The spec does not say what the SoC does
// with these tags. Any effect on speed is a fact of the device, to measure.
//
// The default of every field is its reset value (0). A BD with the default
// `AxiAttr` has the same words as a BD before this header existed.
//
// KeyIdx and the per-BD AxUSER[40:37] (BD word 0) are NOT here: KeyIdx selects
// a key of the privileged register Trusted_Keys (trusted memory) and AxUSER
// [40:37] is "for future extension". Neither is a speed hint.
//
// The words are placed by `build_shim_bd` (rt/shimbd.hpp).
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cstdint>
#include <format>
#include <stdexcept>

namespace launch {

/// AxCACHE[3:0] of the transfer: the 4 bits of the AXI memory type. Bit 0 is
/// bufferable, bit 1 modifiable, bits 2 and 3 are the allocate hints (the
/// meaning of each depends on read or write: see the AXI spec). The allocate
/// bits need the modifiable bit.
/// Only the four values that are not about a cache have a name: the names of the
/// cache modes depend on the direction, and the one field is used by MM2S and
/// S2MM. Any other value of the 4 bits is a `static_cast<AxCache>(bits)`;
/// `check_axi` rejects an illegal one. Add a name when a measurement shows that a
/// cache mode is useful.
enum class AxCache : uint8_t {
  device = 0x0,                          ///< device, non-bufferable (the reset value)
  device_bufferable = 0x1,               ///< device, bufferable
  normal_non_cacheable = 0x2,            ///< normal memory, non-cacheable, non-bufferable
  normal_non_cacheable_bufferable = 0x3, ///< normal memory, non-cacheable, bufferable
};

/// Data_Reuse: a hint of how soon the same data is read again.
enum class DataReuse : uint8_t {
  regular = 0,       ///< default
  non_temporal = 1,  ///< low reuse: do not keep the data
  high_temporal = 2, ///< high reuse: keep the data
  last_use = 3,      ///< no reuse: this is the last use
};

/// IO_Coherence: whether the access is coherent with the caches of the host.
enum class IoCoherence : uint8_t {
  coherent = 0,     ///< the data may be in a remote cache (the access snoops)
  non_coherent = 1, ///< bypass coherence: read and write main memory directly
};

/// The AXI attributes of one shim BD. The default is the reset value of all
/// three fields.
struct AxiAttr {
  AxCache cache = AxCache::device;
  DataReuse reuse = DataReuse::regular;
  IoCoherence coherence = IoCoherence::coherent;

  friend constexpr bool operator==(const AxiAttr &, const AxiAttr &) = default;
};

/// Throws std::invalid_argument if a field does not fit its BD field or breaks
/// the AXI rule (read-allocate and write-allocate need the modifiable bit).
inline void check_axi(const AxiAttr &a) {
  const auto cache = static_cast<uint32_t>(a.cache);
  if (cache > 0xf)
    throw std::invalid_argument(std::format("AxCache {:#x} is more than 4 bits", cache));
  if ((cache & 0xc) && !(cache & 0x2))
    throw std::invalid_argument(
        std::format("AxCache {:#x}: the allocate bits (2, 3) need the modifiable bit (1)", cache));
  if (static_cast<uint32_t>(a.reuse) > 3)
    throw std::invalid_argument(std::format("Data_Reuse {} is more than 2 bits", static_cast<uint32_t>(a.reuse)));
  if (static_cast<uint32_t>(a.coherence) > 1)
    throw std::invalid_argument(
        std::format("IO_Coherence {} is more than 1 bit", static_cast<uint32_t>(a.coherence)));
}

} // namespace launch
