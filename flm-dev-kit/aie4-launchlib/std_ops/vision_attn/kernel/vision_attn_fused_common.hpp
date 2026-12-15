//===- vision_attn_fused_common.hpp - shared attn + Q-pack for vision_attn_fused -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef VISION_ATTN_PARAMS_NS
#include "vision_attn_fused_params.hpp"
#define VISION_ATTN_PARAMS_NS vision_attn_fused
#endif

asm(".equ NO_ATTN_HDR, 1\n.equ ATTN_FUSED_COMMON, 1\n");
#ifdef ATTN_K_PACK_HELPERS
asm(".equ ATTN_K_PACK_HELPERS, 1\n");
#endif
#ifdef ATTN_V_PACK_HELPERS
asm(".equ ATTN_V_PACK_HELPERS, 1\n");
#endif
asm(".include \"asm_row/attn_asm_fast.s\"\n");

extern "C" {
void attn_qk_expn_pass(const void *q, const void *port, void *p0_out, void *p1_out, float c, int nb);
void attn_pv_2tile(const void *p, const void *port, void *y0, void *y1, void *lmax, int steps, int merge);
void attn_drain_kv(const void *port, int nvecs);
void attn_gather_l(const float *yl, float *l);
void attn_finalize_scale(const float *y0, const float *y1, const float *inv, void *o);
void attn_pack_q(void *q_packed, const void *q_raw, const void *k0,
                 int valid_q, uint32_t tail_mask, uint32_t bias0);
#if defined(ATTN_K_PACK_HELPERS) || defined(ATTN_V_PACK_HELPERS)
void attn_put_buf(const void *src, int nvecs);
void attn_put_rep(const void *vec, int nvecs);
#endif
#ifdef ATTN_K_PACK_HELPERS
void attn_put_stride3(const void *src, int nrows, const void *pad_vec, uint32_t mask);
#endif
#ifdef ATTN_V_PACK_HELPERS
void attn_transpose_v_oct_ms(const void *src, uint32_t kbits, int nocts);
void attn_transpose_v_oct_st(void *dst, const void *src, uint32_t kbits, int nocts);
#endif
}

namespace vf {

using namespace VISION_ATTN_PARAMS_NS;

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using m32 = aie::mask<32>;

inline constexpr int PORT_KV = 1;
inline constexpr int TAIL = HEAD_DIM - 64;
inline constexpr int TILE_LEN = QROWS * 64;
inline constexpr uint16_t BIAS0_BF16 = (uint16_t)(__builtin_bit_cast(uint32_t, BIAS0) >> 16);
inline constexpr uint32_t INF_BITS = 0x7f800000u;

struct RescaleTab {
  float f[RESCALE_F_MAX + 1];
  uint16_t bias[RESCALE_MAX + 1];
  uint8_t steps[512];
  bool exact = true;
};
constexpr RescaleTab make_rescale_tab() {
  RescaleTab t{};
  t.f[0] = 1.0f;
  for (int d = 0; d < 512; d++)
    t.steps[d] = (uint8_t)((d * RESCALE_INV + (1 << RESCALE_INV_SHIFT) - 1) >> RESCALE_INV_SHIFT);
  for (int k = 1; k <= RESCALE_F_MAX; k++)
    t.f[k] = t.f[k - 1] * RESCALE;
  for (int n = 0; n <= RESCALE_MAX; n++) {
    const uint32_t u = __builtin_bit_cast(uint32_t, BIAS0 - RESCALE_RAW * (float)n);
    t.exact = t.exact && (u & 0xffffu) == 0;
    t.bias[n] = (uint16_t)(u >> 16);
  }
  return t;
}
constexpr RescaleTab RESCALE_TAB = make_rescale_tab();
static_assert(RESCALE_TAB.exact && RESCALE_TAB.bias[0] == BIAS0_BF16);

inline __attribute__((always_inline)) void lock_acq(void *p, int id, int n) {
  acquire_greater_equal(id, n);
}
inline __attribute__((always_inline)) void lock_rel(void *p, int id, int n) {
  release(id, n);
}

#ifndef VISION_ATTN_MAX_PASS
#define VISION_ATTN_MAX_PASS 4
#endif
#ifndef VISION_ATTN_O_OFF
#define VISION_ATTN_O_OFF 0
#endif
inline int pass_nb(int rem) {
  if constexpr (VISION_ATTN_MAX_PASS == 5)
    return rem <= 5 ? rem : (rem == 6 ? 3 : 5);
  else
    return rem <= 4 ? rem : (rem == 5 ? 3 : 4);
}
inline m32 low_lanes(int n) { return m32::from_uint32(n >= 32 ? ~0u : (1u << n) - 1u); }

inline __attribute__((always_inline)) v32f recip(v32f d) {
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>(0x7EF311C7);
  const v32f two = aie::broadcast<float, 32>(2.0f);
  v32f y = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
#pragma unroll
  for (int i = 0; i < 3; i++) {
    v32f t = aie::sub(two, aie::mul(d, y).to_vector<float>());
    y = aie::mul(y, t).to_vector<float>();
  }
  return y;
}


__attribute__((noinline, minsize)) void fill_v32(void *__restrict dst, int nvecs, uint32_t bits) {
  v32bf v = aie::broadcast<bf16, 32>(__builtin_bit_cast(bf16, (uint16_t)bits));
  for (int i = 0; i < nvecs; i++) ((v32bf *)dst)[i] = v;
}

__attribute__((always_inline)) inline void read_hdr_chunk(int32_t *__restrict hdr) {
#pragma unroll
  for (int i = 0; i < 4; i++)
    ((v16int32 *)hdr)[i] = get_ss_v16int32(PORT_KV);
}

__attribute__((noinline, minsize)) void pack_q_rec(bf16 *__restrict q_packed, const bf16 *__restrict q_raw,
                                          const bf16 *__restrict k0, int valid_q) {
  static_assert(HEAD_DIM > 64 && HEAD_DIM <= 96, "pack_q_rec assumes 65..96 head_dim");
  const int pairs = (valid_q + 1) >> 1;
  if (pairs > 0)
    attn_pack_q(q_packed, q_raw, k0, pairs, (1u << (HEAD_DIM - 64)) - 1u, (uint32_t)BIAS0_BF16);
  if (valid_q < REC_ROWS) {
    v32bf z = broadcast_zero_to_v32bfloat16();
    v32bf *dst0 = (v32bf *)q_packed;
    v32bf *dst1 = (v32bf *)(q_packed + REC_ROWS * 32);
    v32bf *dst2 = (v32bf *)(q_packed + 2 * REC_ROWS * 32);
    for (int r = valid_q; r < REC_ROWS; ++r) {
      dst0[r] = z;
      dst1[r] = z;
      dst2[r] = z;
    }
  }
}

__attribute__((noinline, minsize)) void rescale(uint32_t *yw, uint32_t *q) {
  for (int r = 0; r < QROWS; r++) {
    const int d = (int)(yw[(TILES - 1) * TILE_LEN + r * 64 + L_LANE] >> 23) - (126 + L_TARGET_EXP);
    if (d <= 0)
      continue;
    uint32_t *const w = q + Q_IDX_BIAS / 2 + r * 16;
    const int n0 = w[1];
    int k = RESCALE_TAB.steps[d];  // d < 512: the exponent field has 9 bits with the sign
    k = k < RESCALE_MAX - n0 ? k : RESCALE_MAX - n0;
    w[1] = n0 + k;
    w[0] = (w[0] & 0xffff0000u) | RESCALE_TAB.bias[n0 + k];
    while (k > 0) {  // (a loop with the step RESCALE_F_MAX gets a trip count with a 64-bit multiply: a library call)
      const int kk = k < RESCALE_F_MAX ? k : RESCALE_F_MAX;
      const float f = RESCALE_TAB.f[kk];
      k -= kk;
#pragma unroll
      for (int t = 0; t < 2 * TILES - 1; t++) {
        float *const p = (float *)yw + (t / 2) * TILE_LEN + r * 64 + (t & 1) * 32;
        aie::store_v(p, aie::mul(aie::load_v<32>(p), f).to_vector<float>());
      }
    }
  }
}

__attribute__((noinline)) void finalize(const float *__restrict y, bf16 *__restrict o) {
  alignas(aie::vector_decl_align) float l[QROWS];
  alignas(aie::vector_decl_align) float inv[QROWS];
  attn_gather_l(y + (TILES - 1) * TILE_LEN + L_LANE, l);
  const auto l0 = aie::load_v<32>(l);
  const auto l1 = aie::load_v<32>(l + 32);
  const uint32_t lmax = aie::reduce_max(aie::max(l0.cast_to<uint32_t>(), l1.cast_to<uint32_t>()));
  if (lmax >= INF_BITS) {
    fill_v32(o, QROWS * O_LD / 32, 0x7fc0);
    return;
  }
  aie::store_v(inv, recip(l0));
  aie::store_v(inv + 32, recip(l1));
  attn_finalize_scale(y, y + TILE_LEN, inv, o);
}

__attribute__((noinline)) void run_attn_head(int32_t *__restrict q_in, int32_t *__restrict hdr,
                                             int32_t *__restrict b1, int32_t *__restrict pp,
                                             int32_t r_id, int32_t skip_last = 0) {
  int32_t *const b2 = b1 + BANK_WORDS;
  int32_t *const b3 = b1 + 2 * BANK_WORDS;
  bf16 *const q_packed = (bf16 *)(b3 + B3_Q_OFF);
  bf16 *const o_buf = (bf16 *)(b3 + VISION_ATTN_O_OFF);
  uint32_t *const y = (uint32_t *)b1;

  read_hdr_chunk(hdr);
  const bf16 *const k0 = (const bf16 *)hdr;
  const int32_t *const meta = hdr + 48;
  const int S = meta[META_IDX_S];
  const int blocks = meta[META_IDX_BLOCKS];
  const int q0 = meta[META_IDX_Q0];
  const int rounds = meta[META_IDX_ROUNDS];
  const int kv_vecs = blocks * (BLOCK_WORDS / 16);

  const int active_rds = skip_last ? rounds - 1 : rounds;
  for (int rd = 0; rd < active_rds; rd++) {

    const int q_idx = q0 + rd * ATTN_CORES + r_id;
    const int qslot = pp[PP_IDX_Q];
    pp[PP_IDX_Q] = qslot ^ 1;
    bf16 *const q_raw = (bf16 *)(q_in + qslot * REC_WORDS);
    lock_acq(q_raw, CORE_LOCK_Q_CONS, 1);

    if (q_idx >= blocks) {
      lock_rel(q_raw, CORE_LOCK_Q_PROD, 1);
      attn_drain_kv((const void *)PORT_KV, kv_vecs);
      lock_acq(o_buf, CORE_LOCK_O_PROD, 1);
      lock_rel(o_buf, CORE_LOCK_O_CONS, 1);
      continue;
    }

    int valid_q = S - (q_idx << 6);
    if (valid_q > QROWS) valid_q = QROWS;
    if (valid_q < 0) valid_q = 0;

    pack_q_rec(q_packed, q_raw, k0, valid_q);
    lock_rel(q_raw, CORE_LOCK_Q_PROD, 1);

    alignas(64) uint32_t lm[64];
    aie::store_v(lm + 32, aie::zeros<uint32_t, 16>());
    aie::store_v(lm + 48, aie::zeros<uint32_t, 16>());

    for (int b0 = 0, nb; b0 < blocks; b0 += nb) {
      nb = pass_nb(blocks - b0);
      attn_qk_expn_pass(q_packed, (const void *)PORT_KV, b2, b2 + QROWS * 16, SCORE_SCALE, nb);
      attn_pv_2tile(b2, (const void *)PORT_KV, y, y + TILE_LEN, lm, 2 * nb, b0 > 0);
      if (b0 + nb < blocks && lm[L_LANE] >= __builtin_bit_cast(uint32_t, L_LIMIT))
        rescale(y, (uint32_t *)q_packed);
    }

    lock_acq(o_buf, CORE_LOCK_O_PROD, 1);
    finalize((const float *)y, o_buf);
    lock_rel(o_buf, CORE_LOCK_O_CONS, 1);
  }
  if (skip_last) {
    // Cores 2 & 3 exit 1 round early to pack head h+1 in parallel: drain dummy Q & O locks without KV stream.
    const int qslot = pp[PP_IDX_Q];
    pp[PP_IDX_Q] = qslot ^ 1;
    bf16 *const q_raw = (bf16 *)(q_in + qslot * REC_WORDS);
    lock_acq(q_raw, CORE_LOCK_Q_CONS, 1);
    lock_rel(q_raw, CORE_LOCK_Q_PROD, 1);
  }
}

} // namespace vf
