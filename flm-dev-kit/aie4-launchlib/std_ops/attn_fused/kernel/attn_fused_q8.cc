//===- attn_fused_q8.cc - fused decode attention, Q8_1 KV cache -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "aie4_q8_1.hpp"
#include "attn_fused_q8_params.hpp"
namespace params = attn_fused_q8;
namespace attn_fused = attn_fused_q8;
#include "attn_core_q8.hpp"
#include "attn_core_x_bf16.hpp"
#include "unit_blocks.hpp"

namespace attn_fused_q8 {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf16 = aie::vector<float, MAX_HEADS>;

constexpr int32_t RSQRT_MAGIC = 0x5f3759df;
constexpr int RSQRT_STEPS = 2;
constexpr int STEPS = HEAD_DIM / VEC;
constexpr uint32_t BD_ADDR_HIGH_MASK = 0x1FFFFFFu;

inline vf16 rsqrt16(vf16 v) {
  aie::vector<int32_t, MAX_HEADS> i = aie::vector_cast<int32_t>(v);
  i = aie::sub(aie::broadcast<int32_t, MAX_HEADS>(RSQRT_MAGIC), aie::downshift(i, 1));
  vf16 y = aie::vector_cast<float>(i);
  const vf16 h = aie::mul(v, 0.5f).to_vector<float>();
  for (int it = 0; it < RSQRT_STEPS; it++) {
    const vf16 yy = aie::mul(y, y).to_vector<float>();
    const vf16 t = aie::sub(aie::broadcast<float, MAX_HEADS>(1.5f), aie::mul(h, yy).to_vector<float>());
    y = aie::mul(y, t).to_vector<float>();
  }
  return y;
}

template <bool NORM>
__attribute__((noinline)) void norm_rope(bf16 *restrict x, const bf16 *restrict w, const bf16 *restrict cs,
                                         int heads) {
  alignas(64) float inv[MAX_HEADS];
  if constexpr (NORM) {
    int h = 0;
    for (; h + 4 <= heads; h += 4) {
      const bf16 *x0 = x + h * HEAD_DIM, *x1 = x0 + HEAD_DIM, *x2 = x1 + HEAD_DIM, *x3 = x2 + HEAD_DIM;
      aie::accum<accfloat, VEC> s0 = aie::mul_square(aie::load_v<VEC>(x0));
      aie::accum<accfloat, VEC> s1 = aie::mul_square(aie::load_v<VEC>(x1));
      aie::accum<accfloat, VEC> s2 = aie::mul_square(aie::load_v<VEC>(x2));
      aie::accum<accfloat, VEC> s3 = aie::mul_square(aie::load_v<VEC>(x3));
#pragma unroll
      for (int i = 1; i < STEPS; i++) {
        s0 = aie::mac_square(s0, aie::load_v<VEC>(x0 + VEC * i));
        s1 = aie::mac_square(s1, aie::load_v<VEC>(x1 + VEC * i));
        s2 = aie::mac_square(s2, aie::load_v<VEC>(x2 + VEC * i));
        s3 = aie::mac_square(s3, aie::load_v<VEC>(x3 + VEC * i));
      }
      inv[h] = aie::reduce_add(s0.to_vector<float>());
      inv[h + 1] = aie::reduce_add(s1.to_vector<float>());
      inv[h + 2] = aie::reduce_add(s2.to_vector<float>());
      inv[h + 3] = aie::reduce_add(s3.to_vector<float>());
    }
    for (; h < heads; h++) {
      const bf16 *xh = x + h * HEAD_DIM;
      aie::accum<accfloat, VEC> ss = aie::mul_square(aie::load_v<VEC>(xh));
#pragma unroll
      for (int i = 1; i < STEPS; i++)
        ss = aie::mac_square(ss, aie::load_v<VEC>(xh + VEC * i));
      inv[h] = aie::reduce_add(ss.to_vector<float>());
    }
    aie::accum<accfloat, MAX_HEADS> m(aie::broadcast<float, MAX_HEADS>(EPS));
    m = aie::mac(m, aie::load_v<MAX_HEADS>(inv), 1.0f / HEAD_DIM);
    aie::store_v(inv, rsqrt16(m.to_vector<float>()));
  }
  const vbf c = aie::load_v<VEC>(cs);
  const vbf s = aie::load_v<VEC>(cs + ROPE_HALF);
  for (int h = 0; h < heads; h++) {
    bf16 *xh = x + h * HEAD_DIM;
    constexpr int N = NORM ? STEPS : 2;
    vbf n[N];
    if constexpr (NORM) {
      const float r = inv[h];
#pragma unroll
      for (int i = 0; i < N; i++) {
        const aie::vector<float, VEC> xw =
            aie::mul(aie::load_v<VEC>(xh + VEC * i), aie::load_v<VEC>(w + VEC * i)).to_vector<float>();
        n[i] = aie::mul(xw, r).to_vector<bf16>();
      }
    } else {
      n[0] = aie::load_v<VEC>(xh);
      n[1] = aie::load_v<VEC>(xh + VEC);
    }
    aie::accum<accfloat, VEC> lo = aie::mul(n[0], c);
    lo = aie::msc(lo, n[1], s);
    aie::accum<accfloat, VEC> hi = aie::mul(n[1], c);
    hi = aie::mac(hi, n[0], s);
    aie::store_v(xh, lo.to_vector<bf16>());
    aie::store_v(xh + VEC, hi.to_vector<bf16>());
    if constexpr (NORM) {
#pragma unroll
      for (int i = 2; i < N; i++)
        aie::store_v(xh + VEC * i, n[i]);
    }
  }
}

/// Quantize a 256-bf16 head in place to 288 B Q8_1 (uses a 288 B stack bounce buffer so src and dst can alias).
__attribute__((noinline)) void quant_row_inplace(bf16 *row) {
  alignas(32) uint8_t tmp[Q8_ROW_BYTES];
  aie4_q8_1::quant256_bf16(row, tmp);
  attn_core::copy_row_q8((uint8_t *)row, tmp);
}

inline void bd_address(int32_t *bd, const int32_t *base, uint64_t bytes) {
  const uint32_t lo = (uint32_t)base[0], w0 = (uint32_t)base[1];
  const uint64_t a = ((uint64_t)(w0 & BD_ADDR_HIGH_MASK) << 32 | lo) + bytes;
  bd[0] = (int32_t)((w0 & ~BD_ADDR_HIGH_MASK) | ((uint32_t)(a >> 32) & BD_ADDR_HIGH_MASK));
  bd[1] = (int32_t)(uint32_t)a;
}

__attribute__((noinline)) void bd_words(const int32_t *param, const int32_t *rtp, int32_t *bdw) {
  const uint32_t pos = param[PARAM_IDX_POS], kv_rows = rtp[RTP_IDX_KV_ROWS];
  static_assert(Q8_ROW_BYTES % 32 == 0);
  for (int t = 0; t < 2 * COL_HEADS; t++) {
    const int32_t *base = rtp + (t & 1 ? RTP_IDX_V_BD : RTP_IDX_K_BD);
    const uint32_t r32 = ((t >> 1) * kv_rows + pos) * (Q8_ROW_BYTES / 32);
    bd_address(bdw + BDW_IDX_ROW + 2 * t, base, (uint64_t)r32 << 5);
  }
}

} // namespace attn_fused_q8

extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" void make_eye(bfloat16 *eye) { attn_core::make_eye(eye); }

extern "C" void afq8_attn(int32_t *param, bfloat16 *hdr, uint8_t *kv0, uint8_t *kv1, float *ym, float *y,
                          float *py, bfloat16 *s, const bfloat16 *eye, int32_t *pp, int32_t *len_buf,
                          const int32_t *rtp, int32_t *bdw, int32_t head, int32_t unit, int32_t first, int32_t last,
                          int32_t writes_len, int32_t writes_bdw, int32_t col_unit0, int32_t col_units,
                          int32_t p_full, int32_t h_full, int32_t kv_prod, int32_t kv_cons, int32_t py_full,
                          int32_t o_full, int32_t len_lock, int32_t rtp_lock, int32_t bdw_lock) {
  using namespace attn_fused_q8;
  using namespace attn_core;
  aie::set_rounding(aie::rounding_mode::conv_even);

  acquire_greater_equal(param, p_full, 1);
  const int pos = param[PARAM_IDX_POS];
  const int blocks = pos / BLK + 1;
  const int n = unit_blocks(blocks, unit);
  if (writes_len) {
    int column_blocks = 0;
    for (int u = col_unit0; u < col_unit0 + col_units; u++)
      column_blocks += unit_blocks(blocks, u);
    len_buf[LEN_IDX_WORDS] = column_blocks * BLOCK_WORDS;
    release(len_buf, len_lock, 1);
  }
  acquire_greater_equal(hdr, h_full, 1);
  bfloat16 *q = hdr + 2 * HDR_IDX_Q + head * GROUP * HEAD_DIM;
  bfloat16 *o = hdr + 2 * HDR_IDX_OUT + head * GROUP * HEAD_DIM;
  bfloat16 *k_new = hdr + 2 * HDR_IDX_K + head * HEAD_DIM;
  bfloat16 *v_new = hdr + 2 * HDR_IDX_V + head * HEAD_DIM;
  const bfloat16 *norm = hdr + 2 * HDR_IDX_NORM;
  const bfloat16 *rope = (const bfloat16 *)(param + PARAM_IDX_ROPE);
  norm_rope<HAS_QK_NORM>(q, norm, rope, GROUP);
  norm_rope<HAS_QK_NORM>(k_new, norm + HEAD_DIM, rope, 1);
  quant_row_inplace(k_new);
  quant_row_inplace(v_new);
  const uint8_t *k_q8 = (const uint8_t *)k_new, *v_q8 = (const uint8_t *)v_new;
  if constexpr (HAS_GATE) {
    if (last)
      sigmoid_gate_x(o);
  }
  if (writes_bdw) {
    acquire_greater_equal(rtp, rtp_lock, 1);
    bd_words(param, rtp, bdw);
    release(bdw, bdw_lock, 1);
  }

  clear_partial(ym);
  float *acc = ym, *m = acc + Y_M, *l = acc + Y_L;
  KvRing kv{{kv0, kv1}, pp, kv_prod, kv_cons};
  alignas(aie::vector_decl_align) float m_blk[GROUP];
  alignas(aie::vector_decl_align) float c[GROUP];
  int sub = 0;
  for (int j = 0; j < n; j++) {
    const int lim = pos + 1 - (unit + UNITS * j) * BLK;
    if (sub == 0)
      aie::store_v(l, aie::zeros<float, GROUP>());
    attn_qk<true>(q, kv, s, m_blk, lim, k_q8);
    update_softmax(s, s, m_blk, m, c, l);
    attn_fv<true>(acc, acc, s, eye, c, kv, sub == 0, lim, v_q8);
    if (++sub == SUB) {
      sub = 0;
      if (acc != ym)
        merge_partial_x(ym, ym, ym + Y_M, ym + Y_L, y);
      else if (j != n - 1) {
        acc = y, m = y + Y_M, l = y + Y_L;
        aie::store_v(m, aie::broadcast<float, GROUP>(NEG_INF));
      }
    }
  }
  if (acc != ym && sub != 0)
    merge_partial_x(ym, ym, ym + Y_M, ym + Y_L, y);

  if (!first && unit + 1 < blocks) {
    acquire_greater_equal(py, py_full, 1);
    merge_partial_x(ym, ym, ym + Y_M, ym + Y_L, py);
  }
  if (!last && n > 0)
    release(ym, o_full, 1);
  if (last) {
    if constexpr (HAS_GATE)
      gate_out_x(o, ym, ym + Y_L);
    else
      scale_out_x(o, ym, ym + Y_L);
    release(hdr, o_full, 1);
  }
}
