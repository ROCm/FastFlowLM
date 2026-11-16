//===- unit_blocks.hpp - the blocks of an attn_fused unit ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Block b goes to unit b mod UNITS. Include attn_fused_params.hpp first.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <stdint.h>

/// x / UNITS for 0 <= x < 2^16 without the software division of Peano (__divsi3, hundreds of cycles):
/// a shift for a power of 2, else a multiply and a shift (UNITS = 5: exact for x < 2^18).
inline int div_units(int x) {
  constexpr int U = attn_fused::UNITS;
  if constexpr ((U & (U - 1)) == 0)
    return x >> __builtin_ctz(U);
  else if constexpr (U == 5)
    return (int)(((uint32_t)x * 52429u) >> 18);
  else
    return x / U;
}

/// The blocks of unit u when the cache has `blocks` blocks.
inline int unit_blocks(int blocks, int u) {
  return blocks > u ? div_units(blocks - u + attn_fused::UNITS - 1) : 0;
}
