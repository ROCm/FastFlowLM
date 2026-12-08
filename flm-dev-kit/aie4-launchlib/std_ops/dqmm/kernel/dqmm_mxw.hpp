//===- dqmm_mxw.hpp - design mxw: the asm leaves shared by dqmm_mxw and dqmm_mxws -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Include inside an anonymous namespace. W arrives as packed MX33 pieces (half a 256-k tile: [n 64][132 B]);
// mx_expand (kernel/asm/gen_expand_asm.py) writes a piece as the leaves' ebs8 staging [h 2][n 64][72 B] (9216 B).
//
//===----------------------------------------------------------------------===//

#pragma once

constexpr int PIECE_STAGE_BYTES = 9216;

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
extern "C" void mx_expand(uint8 *dst, const uint8 *src);

// One 256-k chunk of W: its two pieces arrive in the two q slots (ping-pong), each expanded into half of W.
inline __attribute__((always_inline)) void expand_chunk(uint8 *restrict W, uint8 *const q[2], int &pq, int q_prod,
                                                        int q_cons) {
#pragma clang loop unroll(disable)
  for (int piece = 0; piece < 2; ++piece) {
    uint8 *s = q[pq];
    pq ^= 1;
    acquire_greater_equal(s, q_cons, 1);
    mx_expand(W + piece * PIECE_STAGE_BYTES, s);
    release(s, q_prod, 1);
  }
}
