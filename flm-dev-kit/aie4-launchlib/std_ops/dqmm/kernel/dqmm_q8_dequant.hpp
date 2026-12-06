//===- dqmm_q8_dequant.hpp - Q8_0 chunk -> bf16 W in the MMAC order -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The dequant of design q8w: one packed Q8_0 chunk (N_TILE rows x K_CHUNK k, CHUNK_BYTES) into
// W[Q4_GROUPS][N_TILE][K_INNER] bf16 (k fastest), the order dqmm_dequant.hpp writes. The same names as
// dqmm_dequant.hpp (dequant_chunk, fill_pick, make_pick), so dqmm_panel.hpp and dqmm_stream.hpp take it
// through DQMM_DEQUANT_HDR.
//
// Chunk: d fp16 [8 blocks][64 rows] (Q8_D_OFF), then q int8 [8 blocks][64 rows][32 k] (Q8_QS_OFF). Block g row n
// is 32 q of one llama.cpp block_q8_0, and is row (g, n) of W: the bytes are already in the MMAC order.
//
// w = bf16(d q), one rounding (RNE): mul_elem_32(v32int32, float) multiplies the sign-extended q by d (fp32, from fp16
// exactly, subnormals too); the product has 19 significant bits at most, exact in fp32. II 3 for 2 rows (Peano, 2026-12-05);
// the fp16 trick (bits 0x6480 + q = 1152 + q, minus 1152 d) was II 11 with a broadcast offset, II 6 with two VMACs.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>

typedef bfloat16 bf16;

namespace dqmm_kernel {
using namespace params;

inline constexpr int Q8_ROWS = Q4_GROUPS * N_TILE; // rows (block, row) of a chunk, one d each
static_assert(SCALE_WORDS >= Q8_ROWS, "the scratch holds d of each row (fp32)");
static_assert(K_INNER == 32 && Q4_GROUP == 32, "a W row of an MMAC step is one Q8_0 block of 32");

/// No picker in Q8_0 (the buffer stays for the shared kernel signature).
inline void fill_pick(bf16 *) {}

/// The chunk in qw -> W[g][n][k]. First d of each row as fp32 into scale_l1 (SCALE_WORDS fp32); then two rows a trip: one
/// 512 bit load of q, w = bf16(int32(q) d) (an exact product, one rounding).
__attribute__((noinline)) void dequant_chunk(bf16 *restrict W, const uint8 *restrict qw, uint8 *restrict scale_l1, const bf16 *restrict) {
  const v32float16 *restrict dv = (const v32float16 *)(qw + Q8_D_OFF);
  v32float *restrict df = (v32float *)scale_l1;
#pragma clang loop min_iteration_count(Q8_ROWS / 32)
  for (int i = 0; i < Q8_ROWS / 32; i++)
    df[i] = (v32float)mul_elem_32(dv[i], (float16)1.0f); // exact

  const float *restrict d = (const float *)scale_l1;
  const v64int8 *restrict q = (const v64int8 *)(qw + Q8_QS_OFF);
  v64bfloat16 *restrict w = (v64bfloat16 *)W;
#pragma clang loop min_iteration_count(Q8_ROWS / 2)
  for (int p = 0; p < Q8_ROWS / 2; p++) {
    const v64int8 qq = *q++;
    const float d0 = d[0], d1 = d[1];
    d += 2;
    v32accfloat a0 = mul_elem_32(to_v32int32(extract_v32int8(qq, 0), 0, 1), d0);
    v32accfloat a1 = mul_elem_32(to_v32int32(extract_v32int8(qq, 1), 0, 1), d1);
    *w++ = concat(to_v32bfloat16(a0), to_v32bfloat16(a1));
  }
}

} // namespace dqmm_kernel

/// pick = the picker matrix of the Q4_K dequant: none in Q8_0 (the entry stays for the shared design).
extern "C" void make_pick(bf16 *pick) { dqmm_kernel::fill_pick(pick); }
