//===- vision_attn_ovlp_pack.cc - dedicated K+V pack core 3 of vision_attn_ovlp -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "vision_attn_ovlp_params.hpp"

asm(".equ NO_ATTN_HDR, 1\n.equ ATTN_PACK_ONLY, 1\n.equ ATTN_K_PACK_HELPERS, 1\n.equ ATTN_V_PACK_HELPERS, 1\n");
asm(".include \"asm_row/attn_asm_fast.s\"\n");

extern "C" {
void attn_put_buf(const void *src, int nvecs);
void attn_put_rep(const void *vec, int nvecs);
void attn_put_stride3(const void *src, int nrows, const void *pad_vec, uint32_t mask);
void attn_transpose_v_oct_ms(const void *src, uint32_t kbits, int nocts);
void attn_transpose_v_oct_st(void *dst, const void *src, uint32_t kbits, int nocts);
void attn_transpose_v_half_full(void *d1, const void *vh);
void attn_put_vt1(const void *t1_blk, int nhalves);
}

namespace {
using namespace vision_attn_ovlp;
using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using m32 = aie::mask<32>;

inline constexpr int TAIL = HEAD_DIM - 64;
inline constexpr int VT1_BLOCK_BF16 = 2 * VT1_ROWS * 32;

inline void lock_acq(const void *buf, int id, int n) { acquire_greater_equal(id, n); (void)buf; }
inline void lock_rel(const void *buf, int id, int n) { release(id, n); (void)buf; }
inline void put_v32(v32bf v) { put_ms(v16int32(v.cast_to<int32_t>()), 0); }
inline m32 low_lanes(int n) { return m32::from_uint32(n >= 32 ? ~0u : (n <= 0 ? 0u : (1u << n) - 1u)); }
inline int pass_nb(int rem) { return rem <= 5 ? rem : (rem == 6 ? 3 : 5); }

alignas(64) constexpr uint16_t K_ZERO_BITS[32] = {0};
alignas(64) constexpr uint16_t K_VALID_BITS[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3f80, 0x3f80, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(64) constexpr uint16_t K_MASKED_BITS[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0xf149, 0, 0x3f80, 0x3f80, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

__attribute__((noinline)) void pack_kv_head(int32_t *__restrict b1, int32_t *__restrict pp,
                                            const int32_t *__restrict cfg) {
  int32_t *const b2 = b1 + BANK_WORDS;
  int32_t *const b3 = b1 + 2 * BANK_WORDS;
  const int S = cfg[META_IDX_S], blocks = cfg[META_IDX_BLOCKS];
  int kslot = pp[PP_IDX_K], vslot = pp[PP_IDX_V];

  for (int b0 = 0, nb; b0 < blocks; b0 += nb) {
    nb = pass_nb(blocks - b0);
    // Phase A: K for nb blocks (and 4-vec header on b0==0 && i==0)
    for (int i = 0; i < nb; i++) {
      const int b = b0 + i;
      const bf16 *const k_raw = (const bf16 *)(b1 + kslot * REC_WORDS);
      lock_acq(k_raw, CORE_LOCK_K_CONS, 1);
      if (b == 0) {
        attn_put_buf(k_raw, 2);
        put_v32(aie::select(aie::zeros<bf16, 32>(), aie::load_v<32>(k_raw + 64), low_lanes(TAIL)));
        put_ms(*(const v16int32 *)cfg, 0);
      }
      int valid = S - (b << 6);
      if (valid > 64) valid = 64;
      if (valid < 0) valid = 0;
      const int pad = 64 - valid;
      for (int step = 0; step < 3; step++) {
        if (valid)
          attn_put_stride3(k_raw + step * 32, valid, K_VALID_BITS, step < 2 ? ~0u : (1u << TAIL) - 1u);
        if (pad)
          attn_put_rep(step < 2 ? K_ZERO_BITS : K_MASKED_BITS, pad);
      }
      lock_rel(k_raw, CORE_LOCK_K_PROD, 1);
      kslot ^= 1;
    }
    // Phase B: V Tile 0 -> MS 0, V Tile 1 -> b3
    for (int i = 0; i < nb; i++) {
      const int b = b0 + i;
      const bf16 *const v_raw = (const bf16 *)(b2 + vslot * SEND_WORDS);
      lock_acq(v_raw, CORE_LOCK_V_CONS, 1);
      bf16 *const t1_blk = (bf16 *)b3 + i * VT1_BLOCK_BF16;
      for (int half = 0; half < 2; half++) {
        const int nk = S - (b << 6) - (half << 5);
        const uint32_t kbits = nk <= 0 ? 0u : (nk >= 32 ? ~0u : (1u << nk) - 1u);
        const bf16 *const vh = v_raw + half * 256;
        bf16 *const d1 = t1_blk + half * VT1_ROWS * 32;
        if (OCTETS == 9 && kbits == ~0u) {
          attn_transpose_v_half_full(d1, vh);
        } else if (kbits == 0u) {
          attn_put_rep(K_ZERO_BITS, 64);
          v32bf z = broadcast_zero_to_v32bfloat16();
          for (int r = 0; r < VT1_ROWS; r++) ((v32bf *)d1)[r] = z;
        } else {
          attn_transpose_v_oct_ms(vh, kbits, 8);
          if (OCTETS > 8)
            attn_transpose_v_oct_st(d1, vh + 8 * 512, kbits, OCTETS - 8);
          aie::store_v(d1 + (OCTETS - 8) * 8 * 32,
                       aie::select(aie::zeros<bf16, 32>(), aie::broadcast<bf16, 32>((bf16)1.0f),
                                   m32::from_uint32(kbits)));
        }
      }
      lock_rel(v_raw, CORE_LOCK_V_PROD, 1);
      vslot ^= 1;
    }
    // Phase C: V Tile 1 -> MS 0
    static_assert(VT1_ROWS == 9, "attn_put_vt1 assumes VT1_ROWS == 9");
    attn_put_vt1(b3, 2 * nb);
  }
  pp[PP_IDX_K] = kslot;
  pp[PP_IDX_V] = vslot;
}

} // namespace

extern "C" void vision_attn_ovlp_pack_init(int32_t *__restrict pp) {
  for (int i = 0; i < vision_attn_ovlp::PP_LEN; i++)
    pp[i] = 0;
}

extern "C" void vision_attn_ovlp_pack(int32_t *__restrict hdr, int32_t *__restrict b1,
                                      int32_t *__restrict pp, int32_t col) {
  const int kslot = pp[PP_IDX_K];
  pp[PP_IDX_K] = kslot ^ 1;
  int32_t *const pbase = b1 + kslot * REC_WORDS;
  lock_acq(pbase, CORE_LOCK_K_CONS, 1);
  const int S = pbase[PARAM_IDX_S];
  const int blocks = pbase[PARAM_IDX_BLOCKS];
  const int rounds = (pbase[PARAM_IDX_ITEMS] * 21846) >> 16;
  const int whole = pbase[PARAM_IDX_WHOLE];
  const int rem = pbase[PARAM_IDX_REM];
  const int split_q0 = pbase[PARAM_IDX_SPLIT_Q0 + col];
  const int split_rounds = (pbase[PARAM_IDX_SPLIT_ITEMS + col] * 21846) >> 16;
  lock_rel(pbase, CORE_LOCK_K_PROD, 1);

  const int total = whole + (split_rounds > 0 ? rem : 0);
  int32_t *const cfg = hdr + 48;
  cfg[META_IDX_S] = S;
  cfg[META_IDX_BLOCKS] = blocks;
  cfg[META_IDX_Q0] = 0;
  cfg[META_IDX_ROUNDS] = rounds;
  for (int h = 0; h < total; h++) {
    if (h == whole) {
      cfg[META_IDX_Q0] = split_q0;
      cfg[META_IDX_ROUNDS] = split_rounds;
    }
    pack_kv_head(b1, pp, cfg);
  }
}
