//===- qk_norm_rope.cc - Qwen3.6 q/k RMSNorm + partial RoPE -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per head x[256]:  n = bf16(x w / rms(x)),  then on n[0:64]
//   out[d]      = n[d] cos[d] - n[d+32] sin[d]
//   out[d + 32] = n[d+32] cos[d] + n[d] sin[d]      d < 32
// w is q_norm / k_norm as stored in q4nx (it already holds 1 + w).
// (FLM_Xclbin_AIE4/qwen3_6_moe/qk_norm_rope's arithmetic, one row a slot.)
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "qk_norm_rope_design.h"

typedef bfloat16 bf16;
#define LK(n) (48 + (n))

/// 1 / sqrt(v) on 16 lanes: Quake's guess and two Newton steps (the core has
/// no vector rsqrt; scalar float costs ~50 cycles a head).
static inline aie::vector<float, 16> rsqrt16(aie::vector<float, 16> v) {
  aie::vector<int32, 16> i = aie::vector_cast<int32>(v);
  i = aie::sub(aie::broadcast<int32, 16>(0x5f3759df), aie::downshift(i, 1));
  aie::vector<float, 16> y = aie::vector_cast<float>(i);
  aie::vector<float, 16> h = aie::mul(v, 0.5f).to_vector<float>();
  for (int it = 0; it < 2; it++) {
    aie::vector<float, 16> yy = aie::mul(y, y).to_vector<float>();
    aie::vector<float, 16> t = aie::sub(aie::broadcast<float, 16>(1.5f), aie::mul(h, yy).to_vector<float>());
    y = aie::mul(y, t).to_vector<float>();
  }
  return y;
}

/// `heads` heads of 256 in place, all on the rope row `cs`.
static void norm_rope(bf16 *restrict x, bf16 *restrict out, const bf16 *restrict w, const bf16 *restrict cs,
                      int heads) {
  alignas(64) float inv[16];
  for (int h = 0; h < heads; h++)
    chess_prepare_for_pipelining chess_loop_range(1, 16) {
      const bf16 *xh = x + h * QR_DH;
      aie::accum<accfloat, 32> ss = aie::mul_square(aie::load_v<32>(xh));
#pragma unroll
      for (int i = 1; i < QR_DH / 32; i++)
        ss = aie::mac_square(ss, aie::load_v<32>(xh + 32 * i));
      inv[h] = aie::reduce_add(ss.to_vector<float>());
    }
  {
    aie::accum<accfloat, 16> m(aie::broadcast<float, 16>(QR_EPS));
    m = aie::mac(m, aie::load_v<16>(inv), 1.0f / QR_DH);
    aie::store_v(inv, rsqrt16(m.to_vector<float>()));
  }
  const aie::vector<bf16, 32> c = aie::load_v<32>(cs);
  const aie::vector<bf16, 32> s = aie::load_v<32>(cs + QR_HALF);
  for (int h = 0; h < heads; h++)
    chess_prepare_for_pipelining chess_loop_range(1, 16) {
      const bf16 *xh = x + h * QR_DH;
      bf16 *oh = out + h * QR_DH;
      const float r = inv[h];
      aie::vector<bf16, 32> n[QR_DH / 32];
#pragma unroll
      for (int i = 0; i < QR_DH / 32; i++) {
        aie::vector<float, 32> xw = aie::mul(aie::load_v<32>(xh + 32 * i), aie::load_v<32>(w + 32 * i)).to_vector<float>();
        n[i] = aie::mul(xw, r).to_vector<bf16>();
      }
      aie::accum<accfloat, 32> lo = aie::mul(n[0], c);
      lo = aie::msc(lo, n[1], s);
      aie::accum<accfloat, 32> hi = aie::mul(n[1], c);
      hi = aie::mac(hi, n[0], s);
      aie::store_v(oh, lo.to_vector<bf16>());
      aie::store_v(oh + 32, hi.to_vector<bf16>());
#pragma unroll
      for (int i = 2; i < QR_DH / 32; i++)
        aie::store_v(oh + 32 * i, n[i]);
    }
}

/// BD words 0, 1 of `base` (BD word 1, word 0) + `bytes`: the address high
/// field is bits 24:0 of word 0; the bits above it are kept.
static inline void bd_address(int32_t *bd, const int32_t *base, uint64_t bytes) {
  const uint32_t lo = (uint32_t)base[0], w0 = (uint32_t)base[1];
  const uint64_t a = ((uint64_t)(w0 & 0x1FFFFFFu) << 32 | lo) + bytes;
  bd[0] = (int32_t)((w0 & ~0x1FFFFFFu) | ((uint32_t)(a >> 32) & 0x1FFFFFFu));
  bd[1] = (int32_t)(uint32_t)a;
}

extern "C" {

/// Cores 0..2: q rows, one a slot, forever (the next app resets the core).
void qr_q(bf16 *restrict qa0, bf16 *restrict qa1, bf16 *restrict w, bf16 *restrict ro0, bf16 *restrict ro1) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  acquire_greater_equal(LK(QR_LK_W_FULL), 1);
  for (int i = 0;; i ^= 1) {
    bf16 *x = i ? qa1 : qa0;
    acquire_greater_equal(LK(QR_LK_R_FULL), 1);
    acquire_greater_equal(LK(QR_LK_Q_FULL), 1);
    norm_rope(x, x, w, i ? ro1 : ro0, QR_NQ);
    release(LK(QR_LK_Q_DONE), 1);
    release(LK(QR_LK_R_FREE), 1);
  }
}

/// Core 3: its column's k rows of head 0, of head 1 (normed, roped), then
/// its v rows of both heads (as they are). Core (0, 3) first computes every
/// column's pos-dependent shim BD addresses.
void qr_k(int32_t *restrict param, bf16 *restrict ka0, bf16 *restrict ka1, bf16 *restrict ka2, bf16 *restrict w,
          bf16 *restrict ro0, bf16 *restrict ro1, int32_t *restrict rtp, int32_t *restrict bdw, int32_t col) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  acquire_greater_equal(LK(QR_LK_RTP), 1);
  acquire_greater_equal(LK(QR_LK_P_FULL), 1);
  const int rows = rtp[QR_RTP_ROWS];
  if (col == 0) {
    const int L = rtp[QR_RTP_L];
    // word 1: the rope position's offset from the cache row (M-RoPE text after an image; 0 for plain text)
    const uint64_t pos = (uint32_t)param[0], kv_rows = (uint32_t)rtp[QR_RTP_KV_ROWS];
    const int64_t rope_pos = (int64_t)param[0] + param[1];
    for (int c = 0; c < 3; c++) {
      const uint64_t row = pos + (uint32_t)qr_row0(L, c);
      int32_t *b = bdw + c * QR_BDW_COL;
      bd_address(b + 0, rtp + QR_RTP_ROPE, (uint64_t)(rope_pos + qr_row0(L, c)) * QR_ROPE * 2);
      bd_address(b + 2, rtp + QR_RTP_K, row * QR_DH * 2);
      bd_address(b + 4, rtp + QR_RTP_K, (kv_rows + row) * QR_DH * 2);
      bd_address(b + 6, rtp + QR_RTP_V, row * QR_DH * 2);
      bd_address(b + 8, rtp + QR_RTP_V, (kv_rows + row) * QR_DH * 2);
    }
    release(LK(QR_LK_BDW), 1);
  }
  acquire_greater_equal(LK(QR_LK_W_FULL), 1);
  int slot = 0, r = 0;
  for (int pass = 0; pass < 4; pass++)
    for (int j = 0; j < rows; j++) {
      bf16 *x = slot == 0 ? ka0 : slot == 1 ? ka1 : ka2;
      slot = slot == QR_K_SLOTS - 1 ? 0 : slot + 1;
      if (pass < 2) {
        acquire_greater_equal(LK(QR_LK_R_FULL), 1);
        acquire_greater_equal(LK(QR_LK_Q_FULL), 1);
        norm_rope(x, x, w, r ? ro1 : ro0, 1);
        release(LK(QR_LK_R_FREE), 1);
        r ^= 1;
      } else {
        acquire_greater_equal(LK(QR_LK_Q_FULL), 1);
      }
      release(LK(QR_LK_Q_DONE), 1);
    }
}

} // extern "C"
