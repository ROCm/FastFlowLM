//===- vision_attn_fused_ck.cc - core 2 (K pack + attn) of vision_attn_fused -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#define ATTN_K_PACK_HELPERS 1
#include "vision_attn_fused_common.hpp"

namespace {
using namespace vf;

alignas(64) constexpr uint16_t K_ZERO_BITS[32] = {0};
alignas(64) constexpr uint16_t K_VALID_BITS[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3f80, 0x3f80, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(64) constexpr uint16_t K_MASKED_BITS[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0xf149, 0, 0x3f80, 0x3f80, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

inline void put_v32(v32bf v) { put_ms(v16int32(v.cast_to<int32_t>()), 0); }

__attribute__((noinline)) void pack_k_head(int32_t *__restrict b1, int32_t *__restrict pp,
                                           const int32_t *__restrict cfg) {
  int32_t *const b2 = b1 + BANK_WORDS;
  int32_t *const b3 = b1 + 2 * BANK_WORDS;
  const int S = cfg[META_IDX_S], blocks = cfg[META_IDX_BLOCKS];

  int slot = pp[PP_IDX_KV];
  if (slot == 1) {
    // Next DMA writes b2 (not b3!): start Block 0 DMA immediately while CT_MM2S_O finishes draining b3!
    lock_rel(b2, CORE_LOCK_KV_PROD, 1);
    lock_acq(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b2, CORE_LOCK_KV_PROD, 1);
  } else {
    lock_acq(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b3, CORE_LOCK_O_PROD, 1);
    lock_rel(b2, CORE_LOCK_KV_PROD, 2);
  }

  for (int b = 0; b < blocks; b++) {
    int32_t *const base = slot ? b2 : b3;
    lock_acq(base, CORE_LOCK_KV_CONS, 1);
    if (b == 0) {
      const bf16 *const k0_row = (const bf16 *)base;
      attn_put_buf(k0_row, 2);
      put_v32(aie::select(aie::zeros<bf16, 32>(), aie::load_v<32>(k0_row + 64), low_lanes(TAIL)));
      put_ms(*(const v16int32 *)cfg, 0);
    }
    int valid = S - (b << 6);
    if (valid > 64) valid = 64;
    if (valid < 0) valid = 0;
    const int pad = 64 - valid;
    const bf16 *const k_raw = (const bf16 *)base;
    for (int step = 0; step < 3; step++) {
      if (valid)
        attn_put_stride3(k_raw + step * 32, valid, K_VALID_BITS, step < 2 ? ~0u : (1u << TAIL) - 1u);
      if (pad) attn_put_rep(step < 2 ? K_ZERO_BITS : K_MASKED_BITS, pad);
    }
    slot ^= 1;
    if (b + 2 < blocks)
      lock_rel(b2, CORE_LOCK_KV_PROD, 1);
  }
  pp[PP_IDX_KV] = slot;
}

} // namespace

extern "C" void vision_attn_fused_ck_init(int32_t *__restrict pp) {
  for (int i = 0; i < vision_attn_fused::PP_LEN; i++)
    pp[i] = 0;
}

extern "C" void vision_attn_fused_ck(int32_t *__restrict q_in, int32_t *__restrict hdr,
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
  const int S = pbase[PARAM_IDX_S];
  const int blocks = pbase[PARAM_IDX_BLOCKS];
  const int rounds = pbase[PARAM_IDX_ITEMS] >> 2;
  const int whole = pbase[PARAM_IDX_WHOLE];
  const int rem = pbase[PARAM_IDX_REM];
  const int split_q0 = pbase[PARAM_IDX_SPLIT_Q0 + col];
  const int split_rounds = pbase[PARAM_IDX_SPLIT_ITEMS + col] >> 2;

  const int total = whole + (split_rounds > 0 ? rem : 0);
  int32_t *const cfg = hdr + 48;
  cfg[META_IDX_S] = S; cfg[META_IDX_BLOCKS] = blocks; cfg[META_IDX_Q0] = 0; cfg[META_IDX_ROUNDS] = rounds;
  const int ovlp = (((blocks & 3) == 1) || ((blocks & 3) == 2)) && (rounds >= 2) && ((total & 1) == 0);
  for (int h = 0; h < total; h++) {
    if (h == whole) { cfg[META_IDX_Q0] = split_q0; cfg[META_IDX_ROUNDS] = split_rounds; }
    pack_k_head(b1, pp, cfg);
    if (ovlp && h > 0 && h <= whole) {
      lock_acq(b3, CORE_LOCK_O_PROD, 1);
      lock_rel(b3, CORE_LOCK_O_CONS, 1);
    }
    run_attn_head(q_in, hdr, b1, pp, 2, (ovlp && h < whole) ? 1 : 0);
  }
}
