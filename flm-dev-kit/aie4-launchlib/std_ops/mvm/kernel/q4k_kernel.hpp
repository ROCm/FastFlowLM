//===- q4k_kernel.hpp - One Q4_K chunk on the MMAC --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// Shared by mvm_expert.cc and expert_lb.cc.  A chunk is 64 rows x 256 k of
// FLM's Q4_K, w = S s_j q + M m_j (include/q4k_chunk.hpp, docs/q4k_weights.md):
// its first 1280 B (s, m, S, M) are in L1, its 8 KiB of q come on core
// stream 0.
//
// Reduce first, scale after, and the MMAC does every integer -> float step:
// a staged bf16 with bits 0x00vv is v 2^-133, exactly.
//   x:      xs = x 2^k (k per chunk), f = 2^(133 - k), X_j = sum of group j
//   s, m:   staged as 16 inserts; MMACs against e_t 2^120 give s_j 2^-13
//   min:    Pm = [X hi | X lo] 2^k . [m]      two bf16 limbs, 4 MMACs
//   group:  P = xs_j . q_j; a += (s_j 2^-13) P
//   close:  y += S 2^13 f unpair(a) + M f Pm
// P's lanes 32..63 hold lo + 16 hi (PACK=2): hi = (P[n+32] - P[n]) / 16.
// Only the accumulators and the limbs of X_j round.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

#define Q4K_INLINE static inline __attribute__((always_inline))

// ---- Sizes -----------------------------------------------------------------
constexpr unsigned PANEL_ROWS = 64; // output rows per panel = MMAC lanes
constexpr unsigned TILE_K = 32;     // k per group = MMAC depth
constexpr unsigned CHUNK_K = 256;   // k per chunk = one super-block
constexpr unsigned TILES = CHUNK_K / TILE_K; // groups per chunk (8)
// A chunk's L1 part: s, m (16 staging words), then S[64], M[64] bf16.
constexpr unsigned SM_BYTES = 1024, S_OFF = 1024, M_OFF = 1152;

constexpr int LOCK_BASE = 48;    // core-local lock id = LOCK_BASE + design id
constexpr unsigned PP_W = 0;     // pp_state[PP_W]: next W buffer index
constexpr unsigned PP_X = 1;     // pp_state[PP_X]: next x buffer index
constexpr unsigned Q_STREAM = 0; // core input stream port for q

using f32x32 = aie::vector<float, 32>;
using f32x64 = aie::vector<float, 64>;
using acc_t = aie::accum<accfloat, 64>;
using acc32_t = aie::accum<accfloat, 32>;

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
  a.from_vector(aie::load_v<64>(p));
  return a.to_vector<float>();
}

// ---- x of one chunk --------------------------------------------------------
// k = clamp(247 - exponent(max|x|), 6, 126): xs = x 2^k is exact bf16 and
// f = 2^(133 - k) undoes it.  A: the min path's MMAC operands, X_j 2^k as hi
// and lo bf16 limbs at k 8..15 (rows 0..31) and 24..31 (rows 32..63).
// X_j 2^k < 32 2^121 stays inside bf16.
struct XChunk {
  bfloat16 two_k;
  float f;
  aie::vector<bfloat16, 32> A[4];
};

Q4K_INLINE XChunk x_chunk(const bfloat16 *x) {
  const int16_t *xi = (const int16_t *)x;
  const aie::vector<int16_t, 64> mask = aie::broadcast<int16_t, 64>(0x7fff);
  aie::vector<int16_t, 64> m = aie::bit_and(aie::load_v<64>(xi), mask);
#pragma unroll
  for (unsigned i = 1; i < 4; ++i)
    m = aie::max(m, aie::bit_and(aie::load_v<64>(xi + 64 * i), mask));
  int k = 247 - (aie::reduce_max(m) >> 7);
  k = k < 6 ? 6 : (k > 126 ? 126 : k);

  aie::vector<float, 32> X = aie::zeros<float, 32>();
#pragma unroll
  for (unsigned j = 0; j < TILES; ++j) {
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(x + 32 * j));
    X[j] = aie::reduce_add(a.to_vector<float>());
  }
  aie::accum<accfloat, 32> a;
  a.from_vector(aie::mul(X, pow2f(k)).to_vector<float>());
  const f32x32 v = a.to_vector<float>();
  const aie::vector<bfloat16, 32> hi = a.to_vector<bfloat16>();
  a.from_vector(hi);
  a.from_vector(aie::sub(v, a.to_vector<float>()));
  const aie::vector<bfloat16, 32> lo = a.to_vector<bfloat16>();
  const aie::vector<bfloat16, 32> z = aie::zeros<bfloat16, 32>();

  XChunk c;
  c.two_k = two_pow(k);
  c.f = pow2f(133 - k);
  c.A[0] = aie::shuffle_up_fill(hi, z, 8);
  c.A[1] = aie::shuffle_up_fill(lo, z, 8);
  c.A[2] = aie::shuffle_up_fill(hi, z, 24);
  c.A[3] = aie::shuffle_up_fill(lo, z, 24);
  return c;
}

// ---- staging ---------------------------------------------------------------
// One group of q: 16 stream words -> 32 inserts.  Word v, byte j = lo | hi
// << 4: lo -> insert v, the raw byte (lo + 16 hi) -> insert v+16.
Q4K_INLINE void stage_ss() {
  const v64uint8 msk = broadcast_to_v64uint8(0x0F);
#pragma unroll
  for (unsigned v = 0; v < 16; ++v) {
    const v64uint8 b = get_ss_v64uint8(Q_STREAM);
    insert_staging(v64bfloat16(to_v64uint16(b)), v + 16);
    insert_staging(v64bfloat16(to_v64uint16(band(b, msk))), v);
  }
}

// a . B, B as last copied to the matrix register
Q4K_INLINE v64accfloat mm(aie::vector<bfloat16, 32> a) {
  return mac_conf(v32bfloat16(a), undef_v64accfloat(), true);
}
Q4K_INLINE v64accfloat mm_acc(aie::vector<bfloat16, 32> a, v64accfloat acc) {
  return mac_conf(v32bfloat16(a), acc, false);
}
// lanes 0..31 of an MMAC result
Q4K_INLINE f32x32 lo32(v64accfloat P) {
  return acc_t(P).to_vector<float>().extract<32>(0);
}

// pick[t] = e_t 2^120: staged value v 2^-133 -> v 2^-13.  Insert r holds
// rows 2r and 2r+1, so t < 16 reads rows 0..31 and 16 + t rows 32..63, all
// into lanes 0..31.  The table is a buffer of the design, not a static: a
// static is DM image, which every launch writes again.
static bfloat16 (*q4k_pick)[32];

Q4K_INLINE void q4k_init(bfloat16 (*pick)[32]) {
  q4k_pick = pick;
  for (unsigned t = 0; t < 32; ++t) {
    aie::store_v(pick[t], aie::zeros<bfloat16, 32>());
    pick[t][t] = two_pow(120);
  }
}

// ---- one chunk -------------------------------------------------------------
// y += the chunk's 64 rows against x[256].  l1: its first 1280 B; its q is
// next on the stream.  q4k_init() first.
Q4K_INLINE void q4k_chunk(acc_t &y, const uint8_t *l1, const bfloat16 *x) {
  const XChunk xc = x_chunk(x);

  const v64uint8 *smw = (const v64uint8 *)l1;
#pragma unroll
  for (unsigned r = 0; r < 16; ++r)
    insert_staging(v64bfloat16(to_v64uint16(smw[r])), r);
  staging_to_matrix_m32x64bfloat16();
  f32x32 s_lo[TILES], s_hi[TILES];
#pragma unroll
  for (unsigned j = 0; j < TILES; ++j) {
    s_lo[j] = lo32(mm(aie::load_v<32>(q4k_pick[j])));
    s_hi[j] = lo32(mm(aie::load_v<32>(q4k_pick[16 + j])));
  }
  const f32x64 Pm = aie::concat(lo32(mm_acc(xc.A[1], mm(xc.A[0]))),
                                lo32(mm_acc(xc.A[3], mm(xc.A[2]))));

  // a_lo += s_lo P_lo, a_hi += s_hi P_hi, a_x += s_hi P_lo; the hi rows are
  // (a_hi - a_x) / 16.  Group j's MACs go after group j+1's staging.
  acc32_t a_lo = aie::zeros<accfloat, 32>();
  acc32_t a_hi = aie::zeros<accfloat, 32>();
  acc32_t a_x = aie::zeros<accfloat, 32>();
  stage_ss();
  staging_to_matrix_m32x64bfloat16();
  f32x64 P = acc_t(mm(aie::mul(aie::load_v<32>(x), xc.two_k)
                          .to_vector<bfloat16>()))
                 .to_vector<float>();
#pragma unroll
  for (unsigned j = 1; j <= TILES; ++j) {
    f32x64 Pn;
    if (j < TILES) {
      stage_ss();
      staging_to_matrix_m32x64bfloat16();
      Pn = acc_t(mm(aie::mul(aie::load_v<32>(x + 32 * j), xc.two_k)
                        .to_vector<bfloat16>()))
               .to_vector<float>();
    }
    a_lo = aie::mac(a_lo, s_lo[j - 1], P.extract<32>(0));
    a_hi = aie::mac(a_hi, s_hi[j - 1], P.extract<32>(1));
    a_x = aie::mac(a_x, s_hi[j - 1], P.extract<32>(0));
    P = Pn;
  }

  const float fs = 8192.f * xc.f;
  const f32x32 hi = aie::mul(aie::sub(a_hi.to_vector<float>(),
                                      a_x.to_vector<float>()),
                             0.0625f * fs)
                        .to_vector<float>();
  const f32x64 T = aie::concat(
      aie::mul(a_lo.to_vector<float>(), fs).to_vector<float>(), hi);
  y = aie::mac(y, bf16_to_f32((const bfloat16 *)(l1 + S_OFF)), T);
  y = aie::mac(y, bf16_to_f32((const bfloat16 *)(l1 + M_OFF)),
               aie::mul(Pm, xc.f).to_vector<float>());
}

// Called once at core start by the design (clears pp_state).
extern "C" void zero_int32(int32_t *restrict buf, int size) {
  for (int i = 0; i < size; ++i) chess_loop_range(1, )
    buf[i] = 0;
}
