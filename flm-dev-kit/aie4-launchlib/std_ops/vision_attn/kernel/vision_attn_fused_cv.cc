//===- vision_attn_fused_cv.cc - core 3 (V pack + attn) of vision_attn_fused -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#define ATTN_V_PACK_HELPERS 1
#include "vision_attn_fused_common.hpp"
extern "C" void attn_transpose_v_half_full(void *d1, const void *vh);
extern "C" void attn_put_vt1(const void *t1_blk, int nhalves);

namespace {
using namespace vf;

inline constexpr int VT1_BLOCK_BF16 = 2 * VT1_ROWS * 32;

inline int vparam(const int32_t *pbase, int idx) {
  // vrec8 scatters src[4*o + j] -> dst[o * 4*REC_ROWS + j] (strides=(4, 256, 1)).
  return pbase[(idx >> 2) * (4 * REC_ROWS) + (idx & 3)];
}

__attribute__((noinline, minsize)) void pack_v_head(int32_t *__restrict b1, int32_t *__restrict pp,
                                           int S, int blocks) {
  int32_t *const b2 = b1 + BANK_WORDS;
  int32_t *const b3 = b1 + 2 * BANK_WORDS;

  int slot = pp[PP_IDX_KV];
  if (slot == 1) {
    lock_rel(b2, CORE_LOCK_KV_PROD, 1);
    lock_acq(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b2, CORE_LOCK_KV_PROD, 1);
  } else {
    lock_acq(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b2, CORE_LOCK_KV_PROD, 2);
  }

  for (int b0 = 0, nb; b0 < blocks; b0 += nb) {
    nb = pass_nb(blocks - b0);
    for (int i = 0; i < nb; i++) {
      const int b = b0 + i;
      int32_t *const base = slot ? b2 : b3;
      lock_acq(base, CORE_LOCK_KV_CONS, 1);
      const bf16 *const v_raw = (const bf16 *)base;
      bf16 *const t1_blk = (bf16 *)b1 + i * VT1_BLOCK_BF16;
      for (int half = 0; half < 2; half++) {
        const int nk = S - (b << 6) - (half << 5);
        const uint32_t kbits = nk <= 0 ? 0u : (nk >= 32 ? ~0u : (1u << nk) - 1u);
        const bf16 *const vh = v_raw + half * 256;
        bf16 *const d1 = t1_blk + half * VT1_ROWS * 32;
        if (OCTETS == 9 && kbits == ~0u) {
          attn_transpose_v_half_full(d1, vh);
        } else {
          attn_transpose_v_oct_ms(vh, kbits, 8);
          if (OCTETS > 8)
            attn_transpose_v_oct_st(d1, vh + 8 * 512, kbits, OCTETS - 8);
          aie::store_v(d1 + (OCTETS - 8) * 8 * 32,
                       aie::select(aie::zeros<bf16, 32>(), aie::broadcast<bf16, 32>((bf16)1.0f),
                                   m32::from_uint32(kbits)));
        }
      }
      slot ^= 1;
      if (b + 2 < blocks)
        lock_rel(b2, CORE_LOCK_KV_PROD, 1);
    }
    static_assert(VT1_ROWS == 9, "attn_put_vt1 assumes VT1_ROWS == 9 (HEAD_DIM == 72)");
    attn_put_vt1(b1, 2 * nb);
  }
  pp[PP_IDX_KV] = slot;
}

} // namespace

extern "C" void vision_attn_fused_cv_init(int32_t *__restrict pp) {
  for (int i = 0; i < vision_attn_fused::PP_LEN; i++)
    pp[i] = 0;
}

extern "C" __attribute__((minsize)) void vision_attn_fused_cv(int32_t *__restrict q_in, int32_t *__restrict hdr,
                                     int32_t *__restrict b1, int32_t *__restrict pp,
                                     int32_t col) {
  int32_t *const b2 = b1 + BANK_WORDS, *const b3 = b1 + 2 * BANK_WORDS;
  lock_acq(b3, CORE_LOCK_O_PROD, 1);
  lock_rel(b3, CORE_LOCK_O_PROD, 1);
  const int pslot = pp[PP_IDX_KV];
  pp[PP_IDX_KV] = pslot ^ 1;
  int32_t *const pbase = pslot ? b2 : b3;
  lock_rel(b2, CORE_LOCK_KV_PROD, 1);
  lock_acq(pbase, CORE_LOCK_KV_CONS, 1);
  const int S = vparam(pbase, PARAM_IDX_S);
  const int blocks = vparam(pbase, PARAM_IDX_BLOCKS);
  const int whole = vparam(pbase, PARAM_IDX_WHOLE);
  const int rem = vparam(pbase, PARAM_IDX_REM);
  const int split_rounds = vparam(pbase, PARAM_IDX_SPLIT_ITEMS + col) >> 2;

  const int rounds = vparam(pbase, PARAM_IDX_ITEMS) >> 2;
  const int total = whole + (split_rounds > 0 ? rem : 0);
  const int ovlp = (((blocks & 3) == 1) || ((blocks & 3) == 2)) && (rounds >= 2) && ((total & 1) == 0);
  for (int h = 0; h < total; h++) {
    pack_v_head(b1, pp, S, blocks);
    if (ovlp && h > 0 && h <= whole) {
      lock_acq(b3, CORE_LOCK_O_PROD, 1);
      lock_rel(b3, CORE_LOCK_O_CONS, 1);
    }
    run_attn_head(q_in, hdr, b1, pp, 3, (ovlp && h < whole) ? 1 : 0);
  }
}
