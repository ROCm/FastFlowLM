//===- q4k_l1.hpp - One Q4_K chunk in L1 on the MMAC ------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A chunk is PANEL_ROWS rows x CHUNK_K k of FLM's Q4_K, w = S s_j q + M m_j
// (aie4-launchlib/include/q4nx/aie4/q4k_chunk.hpp). All the chunk is in L1:
// s | m, then S at S_OFF, M at M_OFF and q at Q_OFF (Q_GROUP_BYTES a group).
// This file is mvm/kernel/q4k_kernel.hpp (the q groups in hand asm, kernel/asm/
// gen_q4k_groups_asm.py), with the chunk at Q_OFF.
//
// Reduce first, then scale. The MMAC does each integer -> float step: a
// staged bf16 with bits 0x00vv is v 2^-133, exactly.
//   x:      xs = x 2^k (k for each chunk), f = 2^(133 - k), X_j = sum of group j
//   s, m:   SM_INSERTS inserts; MMACs against e_t 2^120 give s_j 2^-13
//   min:    Pm = [X hi | X lo] 2^k . [m]      two bf16 limbs, 4 MMACs
//   group:  P = xs_j . q_j; a += (s_j 2^-13) P
//   close:  y += S 2^13 f unpair(a) + M f Pm
// Lanes 32..63 of P hold lo + 16 hi: hi = (P[n + 32] - P[n]) / 16. Only the
// accumulators and the limbs of X_j round.
//
// Before you include this file, include the params header of the program and
// set the alias: namespace params = <program>;  (moe/iron/moe_design.py has
// the numbers.)
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

namespace q4k {
using namespace params;

#define Q4K_INLINE static inline __attribute__((always_inline))

// The exponent arithmetic of the method (see above)
inline constexpr int STAGE_EXP = 133;   // a staged 0x00vv is v 2^-STAGE_EXP
inline constexpr int PICK_EXP = 120;    // e_t 2^PICK_EXP: staged v -> v 2^-13
inline constexpr int SM_EXP = STAGE_EXP - PICK_EXP; // 13
inline constexpr int X_EXP_TOP = 247;   // k = X_EXP_TOP - exponent(max |x|)
inline constexpr int X_K_MIN = 6, X_K_MAX = 126;
inline constexpr float HI_SCALE = 1.0f / 16; // hi = (P[n + 32] - P[n]) / 16
inline constexpr int HALF = PANEL_ROWS / 2;  // rows of an insert half; lanes of a picker row
inline constexpr int LIMB_LO = 8, LIMB_HI = 24; // lanes of the X limbs in A

static_assert(PICK_LANES == HALF && TILE_K == HALF, "the MMAC is 32 x 64");

using f32x32 = aie::vector<float, HALF>;
using f32x64 = aie::vector<float, PANEL_ROWS>;
using bf16x32 = aie::vector<bfloat16, HALF>;
using acc_t = aie::accum<accfloat, PANEL_ROWS>;
using acc32_t = aie::accum<accfloat, HALF>;

// ---- Small helpers ---------------------------------------------------------
Q4K_INLINE float pow2f(int e) {
  union { int i; float f; } u;
  u.i = (e + 127) << 23;
  return u.f;
}
Q4K_INLINE bfloat16 two_pow(int k) {
  union { uint16_t u; bfloat16 b; } t;
  t.u = (uint16_t)((k + 127) << 7);
  return t.b;
}
Q4K_INLINE f32x64 bf16_to_f32(const bfloat16 *p) {
  acc_t a;
  a.from_vector(aie::load_v<PANEL_ROWS>(p));
  return a.to_vector<float>();
}

// ---- x of one chunk --------------------------------------------------------
// k = clamp(X_EXP_TOP - exponent(max |x|), X_K_MIN, X_K_MAX): xs = x 2^k is
// an exact bf16 and f = 2^(133 - k) undoes it. A: the MMAC operands of the
// min path, X_j 2^k as hi and lo bf16 limbs at k 8..15 (rows 0..31) and
// 24..31 (rows 32..63). X_j 2^k < 32 2^121 stays in bf16.
struct XChunk {
  bf16x32 A[4];
  bfloat16 two_k;
  float f;
};

Q4K_INLINE XChunk x_chunk(const bfloat16 *x) {
  const int16_t *xi = (const int16_t *)x;
  const aie::vector<int16_t, 64> mask = aie::broadcast<int16_t, 64>(0x7fff);
  aie::vector<int16_t, 64> m = aie::bit_and(aie::load_v<64>(xi), mask);
#pragma unroll
  for (int i = 1; i < CHUNK_K / 64; ++i)
    m = aie::max(m, aie::bit_and(aie::load_v<64>(xi + 64 * i), mask));
  int k = X_EXP_TOP - (aie::reduce_max(m) >> 7);
  k = k < X_K_MIN ? X_K_MIN : (k > X_K_MAX ? X_K_MAX : k);

  f32x32 X = aie::zeros<float, HALF>();
#pragma unroll
  for (int j = 0; j < TILES; ++j) {
    acc32_t a;
    a.from_vector(aie::load_v<TILE_K>(x + TILE_K * j));
    X[j] = aie::reduce_add(a.to_vector<float>());
  }
  acc32_t a;
  a.from_vector(aie::mul(X, pow2f(k)).to_vector<float>());
  const f32x32 v = a.to_vector<float>();
  const bf16x32 hi = a.to_vector<bfloat16>();
  a.from_vector(hi);
  a.from_vector(aie::sub(v, a.to_vector<float>()));
  const bf16x32 lo = a.to_vector<bfloat16>();
  const bf16x32 z = aie::zeros<bfloat16, HALF>();

  XChunk c;
  c.two_k = two_pow(k);
  c.f = pow2f(STAGE_EXP - k);
  c.A[0] = aie::shuffle_up_fill(hi, z, LIMB_LO);
  c.A[1] = aie::shuffle_up_fill(lo, z, LIMB_LO);
  c.A[2] = aie::shuffle_up_fill(hi, z, LIMB_HI);
  c.A[3] = aie::shuffle_up_fill(lo, z, LIMB_HI);
  return c;
}

// ---- the q groups (hand asm, kernel/asm/gen_q4k_groups_asm.py) -------------
// Group j: stage q_j (load v, byte = lo | hi << 4: lo -> insert v, the raw
// byte lo + 16 hi -> insert v + Q_GROUP_READS), P = xs_j . q_j, then
// a_lo += s_lo_j P_lo, a_hi += s_hi_j P_hi, a_x += s_hi_j P_lo from zero.
// s: s_lo_j, s_hi_j (HALF each) per group. a: a_lo, a_hi, a_x (HALF each).
extern "C" void q4k_groups(const uint8_t *q, const bfloat16 *xs, const float *s, float *a);
static_assert(TILES == 8 && Q_GROUP_READS == 16 && TILE_K == 32, "see gen_q4k_groups_asm.py");
static bfloat16 xs_buf[CHUNK_K] __attribute__((aligned(64)));
static float s_buf[2 * TILES * HALF] __attribute__((aligned(128)));
static float a_buf[3 * HALF] __attribute__((aligned(128)));

// a . B, B as last copied to the matrix register
Q4K_INLINE v64accfloat mm(bf16x32 a) { return mac_conf(v32bfloat16(a), undef_v64accfloat(), true); }
Q4K_INLINE v64accfloat mm_acc(bf16x32 a, v64accfloat acc) { return mac_conf(v32bfloat16(a), acc, false); }
// lanes 0..31 of an MMAC result
Q4K_INLINE f32x32 lo32(v64accfloat P) { return acc_t(P).to_vector<float>().extract<HALF>(0); }

/// pick (PICK_LANES rows of PICK_LANES bf16): row t = e_t 2^PICK_EXP. Staged
/// v 2^-133 -> v 2^-13. Insert r holds rows 2r and 2r + 1, thus t < 16 reads
/// rows 0..31 and 16 + t rows 32..63, all into lanes 0..31.
Q4K_INLINE void make_pick(bfloat16 *pick) {
  for (int t = 0; t < PICK_LANES; ++t) {
    aie::store_v(pick + t * PICK_LANES, aie::zeros<bfloat16, PICK_LANES>());
    pick[t * PICK_LANES + t] = two_pow(PICK_EXP);
  }
}

// ---- one chunk -------------------------------------------------------------
/// y += the PANEL_ROWS rows of the chunk against x[CHUNK_K]. sm: the L1
/// chunk. xc: x_chunk(x). pick: from make_pick.
Q4K_INLINE void chunk(acc_t &y, const uint8_t *sm, const bfloat16 *x, const XChunk &xc, const bfloat16 *pick) {
  const v64uint8 *smw = (const v64uint8 *)sm;
#pragma unroll
  for (int r = 0; r < SM_INSERTS; ++r)
    insert_staging(v64bfloat16(to_v64uint16(smw[r])), r);
  staging_to_matrix_m32x64bfloat16();
#pragma unroll
  for (int j = 0; j < TILES; ++j) {
    aie::store_v(s_buf + 2 * j * HALF, lo32(mm(aie::load_v<PICK_LANES>(pick + j * PICK_LANES))));
    aie::store_v(s_buf + (2 * j + 1) * HALF, lo32(mm(aie::load_v<PICK_LANES>(pick + (PICK_LANES / 2 + j) * PICK_LANES))));
  }
  const f32x64 Pm = aie::concat(lo32(mm_acc(xc.A[1], mm(xc.A[0]))), lo32(mm_acc(xc.A[3], mm(xc.A[2]))));
#pragma unroll
  for (int j = 0; j < TILES; ++j)
    aie::store_v(xs_buf + TILE_K * j, aie::mul(aie::load_v<TILE_K>(x + TILE_K * j), xc.two_k).to_vector<bfloat16>());

  // the hi rows are (a_hi - a_x) / 16
  q4k_groups(sm + Q_OFF, xs_buf, s_buf, a_buf);
  const f32x32 a_lo = aie::load_v<HALF>(a_buf), a_hi = aie::load_v<HALF>(a_buf + HALF),
               a_x = aie::load_v<HALF>(a_buf + 2 * HALF);
  const float fs = pow2f(SM_EXP) * xc.f;
  const f32x32 hi = aie::mul(aie::sub(a_hi, a_x), HI_SCALE * fs).to_vector<float>();
  const f32x64 T = aie::concat(aie::mul(a_lo, fs).to_vector<float>(), hi);
  y = aie::mac(y, bf16_to_f32((const bfloat16 *)(sm + S_OFF)), T);
  y = aie::mac(y, bf16_to_f32((const bfloat16 *)(sm + M_OFF)), aie::mul(Pm, xc.f).to_vector<float>());
}

#undef Q4K_INLINE

} // namespace q4k
