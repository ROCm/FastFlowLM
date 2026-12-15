//===- dqmm_mx_cvt.hpp - dqmm_mxint8: Q4_K -> internal mxi_za W convert + GLU/MS0 asm decls -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Include inside an anonymous namespace after `using namespace <params>;` (CHUNK_*_OFF, Q4_GROUPS, N_TILE, PICK_LANES).
// Convert: w = fp32((128 + q) a + (c - 128 a)), a = bf16(S s), c = bf16(M m), then the HW quantize per 32 k (kernel/asm/mx_cvt.s).
//
//===----------------------------------------------------------------------===//

#pragma once

constexpr float PICK_SCALE = 0x1p120f;

// The GLU tail (kernel/asm/glu_asm.s, glus_asm.s): h = bf16(bf16(silu(g)) u) -> [rows][32 bf16] (64 B / row).
// tbl [4][32]: 24/17, 2.0, 1.0, -0.0. Rows: a multiple of 4, at least 8.
struct GluTbl {
  float v[4 * 32];
};
constexpr GluTbl glu_tbl() {
  GluTbl t{};
  for (int i = 0; i < 32; i++)
    t.v[i] = 24.0f / 17.0f, t.v[32 + i] = 2.0f, t.v[64 + i] = 1.0f, t.v[96 + i] = -0.0f;
  return t;
}
alignas(128) constexpr GluTbl GLU_TBL = glu_tbl();
extern "C" void mx_glu_bf16(const float *acc, const float *tbl, bf16 *h, int rows);
extern "C" void mx_glus_bf16(const bf16 *gu, const float *tbl, bf16 *h, int rows);
extern "C" void copy_n64(const void *src, void *dst, int n_vecs64);
extern "C" void put_n64_ms(const void *src, int n_vecs64, int tlast);
extern "C" void mx_pair_bf16_fp32_ms(const bf16 *p0, const float *p1, int rows, int tlast);
extern "C" void mx_pair_bf16_ms(const bf16 *p0, const bf16 *p1, int rows, int tlast);
extern "C" void mx_quad_bf16_ms(const bf16 *h0, const bf16 *h3, int panel_bytes, int rows, int tlast);

extern "C" void mx_cvt(uint8 *W, const uint8 *qs, const bf16 *a2, const float *c2);
// Scales a = bf16(S s), c' = fp32(c - 128 a) in the order of mx_cvt: block b = 2 s + h, a2 [b][rr][g] (zip 1),
// c2 [b][g][rr] (zip 4). Asm (kernel/asm/gen_scales_asm.py); it keeps dmb28..31 (spill: 1 KiB, not live).
extern "C" void mx_scales(const uint8 *qw, bf16 *a2, float *c2, const bf16 *pick, uint8 *spill);

// a2 + 7 and c2 + 6 are the start pointers that gen_cvt_asm.py expects (its address schedule).
inline __attribute__((always_inline)) void convert_chunk(uint8 *restrict W, const uint8 *restrict qw, uint8 *restrict scale, const bf16 *restrict pick) {
  bf16 *a2 = (bf16 *)scale;
  float *c2 = (float *)(scale + Q4_GROUPS * N_TILE * 2);
  mx_scales(qw, a2, c2, pick, W);
  mx_cvt(W, qw + CHUNK_QS_OFF, a2 + 7, c2 + 6);
}

