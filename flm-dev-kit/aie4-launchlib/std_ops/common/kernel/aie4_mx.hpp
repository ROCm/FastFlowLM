#ifndef STD_OPS_COMMON_KERNEL_AIE4_MX_HPP
#define STD_OPS_COMMON_KERNEL_AIE4_MX_HPP
//===- common/kernel/aie4_mx.hpp -- shared Peano AIE4 MXINT8 stages -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Reusable MX33 (OCP MXINT8 ebs32, 33 B / 32 values) load, identity-MMAC
// dequantization, and staging primitives for AIE4 cores.
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <cstdint>

namespace aie4_common {

inline constexpr int MX_IDENTITY_POP_BYTES = 132;
inline constexpr int MX_IDENTITY_BYTES = 32 * MX_IDENTITY_POP_BYTES; // 4224 B

/// Build the 64x64 MXINT8 ebs32 identity matrix at `idm` (4224 B) using vector zero stores.
/// `exp_bias`: 127 gives 1.0x scale (m=64 = 2^6, E=127 -> 2^(127-127-6)*64 = 1.0); 126 gives 0.5x.
__attribute__((noinline)) static void mx_make_identity(int8_t *idm, int8_t exp_bias = 127) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < MX_IDENTITY_BYTES / 64; ++i)
    aie::store_v(idm + 64 * i, aie::zeros<int8_t, 64>());
#pragma clang loop unroll(disable)
  for (int c = 0; c < 64; ++c) {
    int8_t *col = idm + (c / 2) * 132 + (c % 2) * 66 + (c / 32) * 33;
    col[0] = exp_bias;
    col[1 + c % 32] = 64;
  }
}

/// Stage the 4224 B MXINT8 identity matrix from L1 `idm` into the `mxi_zb` matrix register.
/// Call once per launch when no bf16 MMAC runs; restage after any bf16 MMAC.
__attribute__((noinline)) static void mx_stage_identity(const int8_t *idm) {
  fifo_state_t f;
#pragma clang loop unroll(disable)
  for (unsigned j = 0; j < 32; ++j) {
    v128mxint8_ebs32_unaligned *pb = (v128mxint8_ebs32_unaligned *)(idm + j * MX_IDENTITY_POP_BYTES);
    fifo_ld_reset(pb, f);
    fifo_ld_pop_1d_byte_staging(pb, f, 0, j);
  }
  staging_to_matrix_m64x64mxint8();
}

/// Combined helper: build + stage identity once at init.
__attribute__((noinline)) static void mx_load_identity(int8_t *idm, int8_t exp_bias = 127) {
  mx_make_identity(idm, exp_bias);
  mx_stage_identity(idm);
}

} // namespace aie4_common

#endif // STD_OPS_COMMON_KERNEL_AIE4_MX_HPP
