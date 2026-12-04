//===- attn_fused_mx.cc - fused decode attention, MXINT8 KV cache -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One attention core of attn_fused_mx, one call a launch. The KV cache is MXINT8 (rows of 8 x 33 B blocks). The core is one unit of one kv head. It gets the param
// with the rope row of the token, then the header (the qkv row and, with HAS_QK_NORM, the norms). It makes the
// (normed,) roped q and k of its kv head in the header, then does its K / V blocks. The last core (unit 0)
// makes the output: with HAS_GATE sigmoid(gate) * attention over the gate of the head, else the attention over
// the q of the head (q is not used after the blocks). The new k and v rows go to MXINT8 over their bf16 rows in
// the header (each core: the block with key pos needs them). The DMA of the last core sends the new k row, the
// new v row and the output from the header.
// The core with writes_bdw changes pos into the shim BD words of the cache rows of its column's heads
// (before its blocks).
// The numbers are in attn_fused_mx_params.hpp (attn_fused/mxint8/iron/attn_fused_mx_design.py).
//
//===----------------------------------------------------------------------===//

#include "attn_fused_mx_params.hpp"
namespace params = attn_fused_mx;
namespace attn_fused = attn_fused_mx; // unit_blocks.hpp reads attn_fused::UNITS
#include "attn_core_mx.hpp"
#include "attn_core_x_mx.hpp"
#include "unit_blocks.hpp"

namespace attn_fused_mx {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf16 = aie::vector<float, MAX_HEADS>;

// 1 / sqrt(v): a bit-trick seed and RSQRT_STEPS Newton steps.
constexpr int32_t RSQRT_MAGIC = 0x5f3759df;
constexpr int RSQRT_STEPS = 2;
constexpr int STEPS = HEAD_DIM / VEC; // vectors in a head

// The shim BD address: bits 24:0 of BD word 0 are the high address bits.
constexpr uint32_t BD_ADDR_HIGH_MASK = 0x1FFFFFFu;

/// 1 / sqrt(v) on MAX_HEADS lanes.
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

/// `heads` heads of x in place. NORM: n = bf16(x w / rms(x)); else n = x. Then the rope row `cs` on n[0 .. ROPE_DIM).
/// With no norm the dims from ROPE_DIM on stay as they are (w is not used).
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
    constexpr int N = NORM ? STEPS : 2; // vectors that the loop makes: with no norm only the rope ones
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
    // ROPE_DIM == 2 VEC: n[0] is the low half, n[1] the high half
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

/// n64 x 64 bf16 -> MXINT8 in the store layout (MX_UNIT_BYTES for each 64 values: 8 x [E][8 int8]). The MX
/// MMAC reads it back as v128mxint8_ebs8 (the same register layout).
__attribute__((noinline)) void quant_qmx(const bf16 *__restrict q, int8_t *__restrict out) {
  v64mxint8_ebs32_unaligned *p = (v64mxint8_ebs32_unaligned *)out;
  fifo_state_t fs;
  fifo_st_reset(fs);
  if constexpr (GROUP == 8) {
#pragma clang loop unroll(disable)
    for (int m = 0; m < 2; m++) {
      const bf16 *qm = q + m * 128;
#pragma clang loop unroll(disable)
      for (int g = 0; g < GROUP; g++) {
        aie::accum<accfloat, 64> a0, a1;
        a0.from_vector(aie::load_v<64>(qm + g * HEAD_DIM));
        a1.from_vector(aie::load_v<64>(qm + g * HEAD_DIM + 64));
        fifo_st_push_conv_v64mxint8_ebs32(p, a0.to_native(), fs);
        fifo_st_push_conv_v64mxint8_ebs32(p, a1.to_native(), fs);
      }
    }
  } else {
    for (int i = 0; i < GROUP * HEAD_DIM / 64; i++) {
      aie::accum<accfloat, 64> a;
      a.from_vector(aie::load_v<64>(q + 64 * i));
      fifo_st_push_conv_v64mxint8_ebs32(p, a.to_native(), fs);
    }
  }
  fifo_st_flush(p, fs);
}

__attribute__((noinline)) void quant_kv_rows(const bf16 *__restrict k_new, const bf16 *__restrict v_new,
                                             int8_t *__restrict out) {
  v64mxint8_ebs32_unaligned *p = (v64mxint8_ebs32_unaligned *)out;
  fifo_state_t fs;
  fifo_st_reset(fs);
  for (int i = 0; i < HEAD_DIM / 64; i++) {
    aie::accum<accfloat, 64> a;
    a.from_vector(aie::load_v<64>(k_new + 64 * i));
    fifo_st_push_conv_v64mxint8_ebs32(p, a.to_native(), fs);
  }
  for (int i = 0; i < HEAD_DIM / 64; i++) {
    aie::accum<accfloat, 64> a;
    a.from_vector(aie::load_v<64>(v_new + 64 * i));
    fifo_st_push_conv_v64mxint8_ebs32(p, a.to_native(), fs);
  }
  fifo_st_flush(p, fs);
}

/// Pack 4 288-bit store-FIFO blocks (144 B = 36 uint32) into 4 MX33 blocks (132 B = 33 aligned uint32) with word shifts/ors.
__attribute__((noinline)) void repack_half132(uint32_t *__restrict dst, const uint32_t *__restrict src) {
  uint32_t rem = 0;
  for (int b = 0; b < 4; b++) {
    const uint32_t *s = src + 9 * b;
    const uint32_t s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3], s4 = s[4], s5 = s[5], s6 = s[6], s7 = s[7], s8 = s[8];
    const uint32_t p[8] = {
        s0,
        s1,
        (s2 & 0xffu) | ((s2 >> 16) << 8) | (s3 << 24),
        (s3 >> 8) | (s4 << 24),
        ((s4 >> 8) & 0xffu) | ((s4 >> 24) << 8) | (s5 << 16),
        (s5 >> 16) | (s6 << 16),
        ((s6 >> 16) & 0xffu) | (s7 << 8),
        (s7 >> 24) | (s8 << 8),
    };
    const uint32_t p8 = s8 >> 24;
    if (b == 0) {
      for (int j = 0; j < 8; j++)
        dst[j] = p[j];
      rem = p8;
    } else {
      const int sh = 8 * b, rsh = 32 - sh;
      for (int j = 0; j < 8; j++) {
        dst[8 * b + j] = rem | (p[j] << sh);
        rem = p[j] >> rsh;
      }
      rem |= p8 << sh;
    }
  }
  dst[32] = rem;
}

/// k and v rows (HEAD_DIM bf16, quantized in tmp) -> MXINT8 cache rows (8 blocks of 33 B) over the rows.
static inline void repack_rows(const int8_t *__restrict tmp, int8_t *__restrict k, int8_t *__restrict v) {
  static_assert(HEAD_DIM == 256 && MX_BLOCK == 32 && MX_UNIT_BYTES == 72 && MX_BLOCK_BYTES == 33);
  const uint32_t *__restrict s = (const uint32_t *)tmp;
  repack_half132((uint32_t *)k, s);
  repack_half132((uint32_t *)k + 33, s + 36);
  repack_half132((uint32_t *)v, s + 72);
  repack_half132((uint32_t *)v + 33, s + 108);
}

/// BD words 0, 1 of `base` (BD word 1, word 0) + `bytes`. The bits of word 0 above the address field stay.
inline void bd_address(int32_t *bd, const int32_t *base, uint64_t bytes) {
  const uint32_t lo = (uint32_t)base[0], w0 = (uint32_t)base[1];
  const uint64_t a = ((uint64_t)(w0 & BD_ADDR_HIGH_MASK) << 32 | lo) + bytes;
  bd[0] = (int32_t)((w0 & ~BD_ADDR_HIGH_MASK) | ((uint32_t)(a >> 32) & BD_ADDR_HIGH_MASK));
  bd[1] = (int32_t)(uint32_t)a;
}

/// The shim BD words of cache row pos of K and V of the COL_HEADS heads of the column. The RTP has the address
/// of row 0 of the column's head 0 (the row BDs as the host wrote them).
__attribute__((noinline)) void bd_words(const int32_t *param, const int32_t *rtp, int32_t *bdw) {
  const uint32_t pos = param[PARAM_IDX_POS], kv_rows = rtp[RTP_IDX_KV_ROWS];
  static_assert(MX_ROW_BYTES % 8 == 0, "the shift below");
  for (int t = 0; t < 2 * COL_HEADS; t++) { // K, V of column head t / 2
    const int32_t *base = rtp + (t & 1 ? RTP_IDX_V_BD : RTP_IDX_K_BD);
    // A 32-bit multiply (rows * 33 < 2^32), then a 64-bit shift: no __muldi3 (it costs PM)
    const uint32_t r8 = ((t >> 1) * kv_rows + pos) * (MX_ROW_BYTES / 8);
    bd_address(bdw + BDW_IDX_ROW + 2 * t, base, (uint64_t)r8 << 3);
  }
}

} // namespace attn_fused_mx

/// pp[0 .. n) = 0. The core calls it one time, before its loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// eye = the 64 x 64 MX identity. The core calls it one time, before its loop.
extern "C" void make_eye(int8_t *eye) { attn_core::make_eye_mx(eye); }

// Trace sync points (make trace): the start and the end of the launch. Peano moves a bare event0() past a call.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" void afs_attn(int32_t *param, bfloat16 *hdr, int8_t *kv0, int8_t *kv1, float *ym, float *y,
                         float *py, bfloat16 *s, const int8_t *eye, int8_t *qmx, int8_t *rowq, int32_t *pp,
                         int32_t *len_buf,
                         const int32_t *rtp, int32_t *bdw, int32_t head, int32_t unit, int32_t first, int32_t last,
                         int32_t writes_len, int32_t writes_bdw, int32_t col_unit0, int32_t col_units,
                         int32_t p_full, int32_t h_full, int32_t kv_prod, int32_t kv_cons, int32_t py_full,
                         int32_t o_full, int32_t len_lock, int32_t rtp_lock, int32_t bdw_lock) {
  using namespace attn_fused_mx;
  using namespace attn_core;
  trace_sync0();
  aie::set_rounding(aie::rounding_mode::conv_even);

  acquire_greater_equal(param, p_full, 1);
  const int pos = param[PARAM_IDX_POS];
  const int blocks = pos / BLK + 1;
  const int n = unit_blocks(blocks, unit);
  if (writes_len) { // the length of the K / V streams of the column (BD word 2): the controller copies it
    int column_blocks = 0;
    for (int u = col_unit0; u < col_unit0 + col_units; u++)
      column_blocks += unit_blocks(blocks, u);
    len_buf[LEN_IDX_WORDS] = column_blocks * BLOCK_WORDS;
    release(len_buf, len_lock, 1);
  }
  // The header: the qkv row (| q_norm | k_norm with HAS_QK_NORM) (bf16 index = 2 x int32 index). q and k of the
  // kv head get the norm (HAS_QK_NORM) and the rope in place; v stays as it is.
  // o: where the last core makes the output: the gate of the head (HAS_GATE), else its q.
  acquire_greater_equal(hdr, h_full, 1);
  bfloat16 *q = hdr + 2 * HDR_IDX_Q + head * GROUP * HEAD_DIM;
  bfloat16 *o = hdr + 2 * HDR_IDX_OUT + head * GROUP * HEAD_DIM;
  bfloat16 *k_new = hdr + 2 * HDR_IDX_K + head * HEAD_DIM;
  bfloat16 *v_new = hdr + 2 * HDR_IDX_V + head * HEAD_DIM;
  const bfloat16 *norm = hdr + 2 * HDR_IDX_NORM;
  const bfloat16 *rope = (const bfloat16 *)(param + PARAM_IDX_ROPE);
  norm_rope<HAS_QK_NORM>(q, norm, rope, GROUP);
  norm_rope<HAS_QK_NORM>(k_new, norm + HEAD_DIM, rope, 1);
  quant_qmx(q, qmx);
  int8_t *k_mx = (int8_t *)k_new, *v_mx = (int8_t *)v_new; // the MX rows over the bf16 rows
  quant_kv_rows(k_new, v_new, rowq);
  repack_rows(rowq, k_mx, v_mx);
  if constexpr (HAS_GATE) {
    if (last)
      sigmoid_gate_x(o);
  }
  if (writes_bdw) { // before the blocks: the controller writes the RTP right after it pushes the K / V streams
    acquire_greater_equal(rtp, rtp_lock, 1);
    bd_words(param, rtp, bdw);
    release(bdw, bdw_lock, 1);
  }
  // ym: the partial of the unit (sent on). The first SUB blocks go straight into ym; the next ones into y, then
  // merged into ym. acc: the buffer of the group in progress (y, max m, sum l).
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
    // The block with key pos (lim <= BLK) has the cache row pos from the header, not from DDR
    attn_qk<true>(qmx, kv, s, m_blk, lim, k_mx);
    update_softmax(s, s, m_blk, m, c, l);
    attn_fv<true>(acc, acc, s, eye, c, kv, sub == 0, lim, v_mx);
    if (++sub == SUB) { // a group is done
      sub = 0;
      if (acc != ym)
        merge_partial_x(ym, ym, ym + Y_M, ym + Y_L, y);
      else if (j != n - 1) { // more blocks: the next group goes into y
        acc = y, m = y + Y_M, l = y + Y_L;
        aie::store_v(m, aie::broadcast<float, GROUP>(NEG_INF));
      }
    }
  }
  if (acc != ym && sub != 0) // the last group is not full
    merge_partial_x(ym, ym, ym + Y_M, ym + Y_L, y);

  // Unit u has blocks iff u < blocks, so all units above an empty unit are empty too. An empty partial adds
  // nothing: an empty unit sends nothing and its next unit takes nothing (no DMA stays in flight).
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
  trace_sync1();
}
