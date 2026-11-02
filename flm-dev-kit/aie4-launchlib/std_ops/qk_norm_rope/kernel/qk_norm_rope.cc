//===- qk_norm_rope.cc - Qwen3.6 q / k RMSNorm + partial rope ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// For each head x[HEAD_DIM]: n = bf16(x w / rms(x)). Then on n[0 .. ROPE_DIM):
//   out[d]             = n[d] cos[d] - n[d + ROPE_HALF] sin[d]
//   out[d + ROPE_HALF] = n[d + ROPE_HALF] cos[d] + n[d] sin[d]     d < ROPE_HALF
// w is q_norm or k_norm as q4nx keeps it (it is 1 + w already).
//
// qr_q_row: one q row (all q heads) of a q core. The core body does the
// locks. qr_kv: one launch of the k core; the kernel does its row locks
// (iron/qk_norm_rope_design.py gives the lock values as arguments).
// qr_bd_words: the pos-dependent shim BD words of core (0, K_CORE).
// pp[PP_IDX_SLOT] is the slot of the next row, pp[PP_IDX_ROPE] the slot of
// the next rope row. The numbers come from qk_norm_rope_params.hpp, which
// qk_norm_rope_design.py --header makes (read-only).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "qk_norm_rope_params.hpp"

namespace qk_norm_rope {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf16 = aie::vector<float, MAX_HEADS>;

// 1 / sqrt(v): a bit-trick seed and RSQRT_STEPS Newton steps. AIE4 has no
// vector rsqrt.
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

/// `heads` heads of x in place, all with the rope row `cs`.
__attribute__((noinline)) void norm_rope(bf16 *restrict x, const bf16 *restrict w, const bf16 *restrict cs,
                                         int heads) {
  alignas(64) float inv[MAX_HEADS];
  for (int h = 0; h < heads; h++) {
    const bf16 *xh = x + h * HEAD_DIM;
    aie::accum<accfloat, VEC> ss = aie::mul_square(aie::load_v<VEC>(xh));
#pragma unroll
    for (int i = 1; i < STEPS; i++)
      ss = aie::mac_square(ss, aie::load_v<VEC>(xh + VEC * i));
    inv[h] = aie::reduce_add(ss.to_vector<float>());
  }
  {
    aie::accum<accfloat, MAX_HEADS> m(aie::broadcast<float, MAX_HEADS>(EPS));
    m = aie::mac(m, aie::load_v<MAX_HEADS>(inv), 1.0f / HEAD_DIM);
    aie::store_v(inv, rsqrt16(m.to_vector<float>()));
  }
  const vbf c = aie::load_v<VEC>(cs);
  const vbf s = aie::load_v<VEC>(cs + ROPE_HALF);
  for (int h = 0; h < heads; h++) {
    bf16 *xh = x + h * HEAD_DIM;
    const float r = inv[h];
    vbf n[STEPS];
#pragma unroll
    for (int i = 0; i < STEPS; i++) {
      const aie::vector<float, VEC> xw =
          aie::mul(aie::load_v<VEC>(xh + VEC * i), aie::load_v<VEC>(w + VEC * i)).to_vector<float>();
      n[i] = aie::mul(xw, r).to_vector<bf16>();
    }
    // ROPE_DIM == 2 VEC: n[0] is the low half, n[1] the high half
    aie::accum<accfloat, VEC> lo = aie::mul(n[0], c);
    lo = aie::msc(lo, n[1], s);
    aie::accum<accfloat, VEC> hi = aie::mul(n[1], c);
    hi = aie::mac(hi, n[0], s);
    aie::store_v(xh, lo.to_vector<bf16>());
    aie::store_v(xh + VEC, hi.to_vector<bf16>());
#pragma unroll
    for (int i = 2; i < STEPS; i++)
      aie::store_v(xh + VEC * i, n[i]);
  }
}

/// BD words 0, 1 of `base` (BD word 1, word 0) + `bytes`. The bits of word 0
/// above the address field stay the same.
inline void bd_address(int32_t *bd, const int32_t *base, uint64_t bytes) {
  const uint32_t lo = (uint32_t)base[0], w0 = (uint32_t)base[1];
  const uint64_t a = ((uint64_t)(w0 & BD_ADDR_HIGH_MASK) << 32 | lo) + bytes;
  bd[0] = (int32_t)((w0 & ~BD_ADDR_HIGH_MASK) | ((uint32_t)(a >> 32) & BD_ADDR_HIGH_MASK));
  bd[1] = (int32_t)(uint32_t)a;
}

/// The slot after slot s of n slots (no modulo: a modulo is a library call).
inline int32_t next_slot(int32_t s, int32_t n) { return s + 1 == n ? 0 : s + 1; }

/// The locks of the k core kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned k_full, k_done, rope_free, rope_full;
};

} // namespace qk_norm_rope

using namespace qk_norm_rope;

// The entry points take one argument for each slot.
static_assert(Q_SLOTS == 2 && ROPE_SLOTS == 2 && K_SLOTS == 3, "change the slot arguments of the entry points");

/// pp[0 .. n) = 0. The core calls it one time, before its loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// One q row (Q_HEADS heads) of a q core, in its slot pp[PP_IDX_SLOT], with
/// the rope row in slot pp[PP_IDX_ROPE].
extern "C" void qr_q_row(bf16 *qa0, bf16 *qa1, const bf16 *w, const bf16 *ro0, const bf16 *ro1, int32_t *pp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  bf16 *const qa[Q_SLOTS] = {qa0, qa1};
  const bf16 *const ro[ROPE_SLOTS] = {ro0, ro1};
  norm_rope(qa[pp[PP_IDX_SLOT]], w, ro[pp[PP_IDX_ROPE]], Q_HEADS);
  pp[PP_IDX_SLOT] = next_slot(pp[PP_IDX_SLOT], Q_SLOTS);
  pp[PP_IDX_ROPE] = next_slot(pp[PP_IDX_ROPE], ROPE_SLOTS);
}

/// Core (0, K_CORE): the pos-dependent shim BD words of each column. pos is
/// param[PARAM_IDX_POS]; the rope row of row 0 is pos +
/// param[PARAM_IDX_ROPE_OFFSET] (M-RoPE text after an image; 0 for plain text).
extern "C" void qr_bd_words(const int32_t *param, const int32_t *rtp, int32_t *bdw) {
  const uint64_t pos = (uint32_t)param[PARAM_IDX_POS], kv_rows = (uint32_t)rtp[RTP_IDX_KV_ROWS];
  const int64_t rope_pos = (int64_t)param[PARAM_IDX_POS] + param[PARAM_IDX_ROPE_OFFSET];
  for (int c = 0; c < COLS; c++) {
    const int32_t row0 = rtp[RTP_IDX_ROW0 + c];
    const uint64_t row = pos + (uint32_t)row0;
    int32_t *b = bdw + c * BDW_COL_LEN;
    bd_address(b + BDW_IDX_ROPE, rtp + RTP_IDX_ROPE_BD, (uint64_t)(rope_pos + row0) * ROPE_DIM * sizeof(bf16));
    for (int i = 0; i < 2 * KV_HEADS; i++) {
      const int32_t *base = rtp + (i < KV_HEADS ? RTP_IDX_K_BD : RTP_IDX_V_BD);
      const uint64_t head = i < KV_HEADS ? i : i - KV_HEADS;
      bd_address(b + BDW_IDX_OUT + 2 * i, base, (head * kv_rows + row) * HEAD_DIM * sizeof(bf16));
    }
  }
}

/// One launch of the k core: rtp[RTP_IDX_ROW_COUNT] rows of k head 0, of k
/// head 1, ... (normed, roped), then of each v head (as they are).
extern "C" void qr_kv(bf16 *ka0, bf16 *ka1, bf16 *ka2, const bf16 *w, const bf16 *ro0, const bf16 *ro1,
                      const int32_t *rtp, int32_t *pp, int32_t k_full, int32_t k_done, int32_t rope_free,
                      int32_t rope_full) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const Locks lk{(unsigned)k_full, (unsigned)k_done, (unsigned)rope_free, (unsigned)rope_full};
  bf16 *const ka[K_SLOTS] = {ka0, ka1, ka2};
  const bf16 *const ro[ROPE_SLOTS] = {ro0, ro1};
  const int rows = rtp[RTP_IDX_ROW_COUNT];
  for (int pass = 0; pass < 2 * KV_HEADS; pass++)
    for (int j = 0; j < rows; j++) {
      bf16 *x = ka[pp[PP_IDX_SLOT]];
      acquire_greater_equal(x, lk.k_full, 1);
      if (pass < KV_HEADS) {
        const bf16 *cs = ro[pp[PP_IDX_ROPE]];
        acquire_greater_equal(cs, lk.rope_full, 1);
        norm_rope(x, w, cs, 1);
        release(const_cast<bf16 *>(cs), lk.rope_free, 1);
        pp[PP_IDX_ROPE] = next_slot(pp[PP_IDX_ROPE], ROPE_SLOTS);
      }
      release(x, lk.k_done, 1);
      pp[PP_IDX_SLOT] = next_slot(pp[PP_IDX_SLOT], K_SLOTS);
    }
}
