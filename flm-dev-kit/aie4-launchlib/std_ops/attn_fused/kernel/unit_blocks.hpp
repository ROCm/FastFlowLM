//===- unit_blocks.hpp - the blocks of an attn_fused unit ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Block b goes to unit b mod UNITS. Include attn_fused_params.hpp first.
//
//===----------------------------------------------------------------------===//

#pragma once

/// The blocks of unit u when the cache has `blocks` blocks.
inline int unit_blocks(int blocks, int u) {
  return blocks > u ? (blocks - u + attn_fused::UNITS - 1) / attn_fused::UNITS : 0;
}
