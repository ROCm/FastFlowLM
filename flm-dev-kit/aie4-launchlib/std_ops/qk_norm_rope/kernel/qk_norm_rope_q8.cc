//===- qk_norm_rope_q8.cc - q / k RMSNorm + partial rope, Q8_1 K / V -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Q8_1 qkv in, Q8_1 q out, Q8_1 K/V cache out. V passes through bit-exact on MS0
// without dequant/requant.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <algorithm>

#include "aie4_q8_1.hpp"
#include "qk_norm_rope_q8_params.hpp"

namespace qk_norm_rope_q8 {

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

inline float lane_sum(aie::accum<accfloat, VEC> s) {
  const aie::vector<float, VEC> t32 = s.to_vector<float>();
  vf16 t = aie::add(t32.extract<16>(0), t32.extract<16>(1));
  t = aie::add(t, aie::shuffle_down(t, 8));
  t = aie::add(t, aie::shuffle_down(t, 4));
  t = aie::add(t, aie::shuffle_down(t, 2));
  t = aie::add(t, aie::shuffle_down(t, 1));
  return t[0];
}

/// Quantize `groups` 256-value bf16 groups from `x` and stream 288 B Q8_1 per group on MS0.
__attribute__((noinline)) static void put_bf16_as_q8_ms(const bf16 *restrict x, int groups, int tlast_last) {
  const aie::vector<int32, 32> kAbsMask = aie::broadcast<int32, 32>(0x7FFFFFFF);
  const aie::vector<int8, 32> kMin = aie::broadcast<int8, 32>(-127);
  alignas(32) bf16 ds_buf[16];
  for (int g = 0; g < groups; ++g) {
    const bf16 *restrict gx = x + g * 256;
#pragma clang loop unroll(disable)
    for (int b = 0; b < 8; ++b) {
      aie::accum<accfloat, 32> acc;
      acc.from_vector(aie::load_v<32>(gx + b * 32));
      const aie::vector<float, 32> v = acc.to_vector<float>();
      const int32 imax = aie::reduce_max(aie::bit_and(v.cast_to<int32>(), kAbsMask));
      const float amax = __builtin_bit_cast(float, imax);
      const bf16 db = (bf16)(amax * (1.0f / 127.0f));
      const float df = (float)db;
      const float rc = (df > 0.0f) ? aie::inv(df) : 0.0f;
      const float inv_d = rc * (2.0f - df * rc);
      const aie::vector<float, 32> scaled = aie::mul(v, inv_d).to_vector<float>();
      const aie::vector<int8, 32> q = aie::max(aie::to_fixed<int8>(scaled, 0), kMin);
      put_ms((v8int32)q, 0);
      const int sum_q = (int)aie::reduce_add(q.unpack());
      ds_buf[b] = db;
      ds_buf[8 + b] = (bf16)(df * aie::to_float(sum_q));
    }
    put_ms((v8int32)aie::load_v<16>(ds_buf), (g == groups - 1) ? tlast_last : 0);
  }
}

template <int HPR>
__attribute__((noinline)) void norm_rope(bf16 *restrict x, const bf16 *restrict w, const bf16 *restrict cs,
                                         int heads) {
  alignas(64) float inv[MAX_HEADS];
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
    inv[h] = lane_sum(s0);
    inv[h + 1] = lane_sum(s1);
    inv[h + 2] = lane_sum(s2);
    inv[h + 3] = lane_sum(s3);
  }
  for (; h < heads; h++) {
    const bf16 *xh = x + h * HEAD_DIM;
    aie::accum<accfloat, VEC> ss = aie::mul_square(aie::load_v<VEC>(xh));
#pragma unroll
    for (int i = 1; i < STEPS; i++)
      ss = aie::mac_square(ss, aie::load_v<VEC>(xh + VEC * i));
    inv[h] = lane_sum(ss);
  }
  {
    aie::accum<accfloat, MAX_HEADS> m(aie::broadcast<float, MAX_HEADS>(EPS));
    m = aie::mac(m, aie::load_v<MAX_HEADS>(inv), 1.0f / HEAD_DIM);
    aie::store_v(inv, rsqrt16(m.to_vector<float>()));
  }
  static_assert(HPR == 1 || HPR == Q_HEADS);
  constexpr int CS_STEP = HPR == 1 ? ROPE_DIM : 0;
  auto stage1 = [&](bf16 *xh, float r, vbf &n0, vbf &n1) __attribute__((always_inline)) {
    vbf n[STEPS];
#pragma unroll
    for (int i = 0; i < STEPS; i++) {
      const aie::vector<float, VEC> xw =
          aie::mul(aie::load_v<VEC>(xh + VEC * i), aie::load_v<VEC>(w + VEC * i)).to_vector<float>();
      n[i] = aie::mul(xw, r).to_vector<bf16>();
    }
#pragma unroll
    for (int i = 2; i < STEPS; i++)
      aie::store_v(xh + VEC * i, n[i]);
    n0 = n[0];
    n1 = n[1];
  };
  auto rope = [&](bf16 *xh, const bf16 *csh, vbf n0, vbf n1) __attribute__((always_inline)) {
    const vbf c = aie::load_v<VEC>(csh);
    const vbf sn = aie::load_v<VEC>(csh + ROPE_HALF);
    aie::accum<accfloat, VEC> lo = aie::mul(n0, c);
    lo = aie::msc(lo, n1, sn);
    aie::accum<accfloat, VEC> hi = aie::mul(n1, c);
    hi = aie::mac(hi, n0, sn);
    aie::store_v(xh, lo.to_vector<bf16>());
    aie::store_v(xh + VEC, hi.to_vector<bf16>());
  };
  if (heads > 0) {
    vbf n0, n1;
    bf16 *xp = x;
    const bf16 *csp = cs;
    stage1(xp, inv[0], n0, n1);
    for (h = 0; h + 1 < heads; h++) {
      vbf m0, m1;
      stage1(xp + HEAD_DIM, inv[h + 1], m0, m1);
      rope(xp, csp, n0, n1);
      n0 = m0;
      n1 = m1;
      xp += HEAD_DIM;
      csp += CS_STEP;
    }
    rope(xp, csp, n0, n1);
  }
  if constexpr (HPR != 1)
    put_bf16_as_q8_ms(x, heads * (HEAD_DIM / Q8_GRP), 1);
}

inline void bd_address(int32_t *bd, const int32_t *base, uint64_t bytes) {
  const uint32_t lo = (uint32_t)base[0], w0 = (uint32_t)base[1];
  const uint64_t a = ((uint64_t)(w0 & BD_ADDR_HIGH_MASK) << 32 | lo) + bytes;
  bd[0] = (int32_t)((w0 & ~BD_ADDR_HIGH_MASK) | ((uint32_t)(a >> 32) & BD_ADDR_HIGH_MASK));
  bd[1] = (int32_t)(uint32_t)a;
}

inline int32_t next_slot(int32_t s, int32_t n) { return s + 1 == n ? 0 : s + 1; }

inline void copy_piece(bf16 *restrict dst, const bf16 *restrict src) {
  for (int i = 0; i < ROPE_DIM; i += VEC)
    aie::store_v(dst + i, aie::load_v<VEC>(src + i));
}

/// Q8_1 -> bf16 in place (o and q8 alias inside the tail of each slot: DO NOT mark restrict).
__attribute__((noinline)) void deq_q8_inplace(bf16 *o, const uint8_t *q8, int heads, int step) {
  const uint8_t *src = q8;
  bf16 *dst = o;
  for (int h = 0; h < heads; ++h, src += step, dst += HEAD_DIM) {
    for (int g = 0; g < HEAD_DIM / Q8_GRP; ++g) {
      const uint8_t *grp = src + g * Q8_GRP_BYTES;
      bf16 *gdst = dst + g * Q8_GRP;
      const aie::vector<bf16, 16> ds = aie::load_v<16>((const bf16 *)(grp + 256));
#pragma clang loop unroll(disable)
      for (int b = 0; b < 8; ++b) {
        const aie::vector<int8, 32> q = aie::load_v<32>((const int8 *)(grp + 32 * b));
        const aie::vector<float, 32> qf = aie::to_float<float>(q, 0);
        aie::store_v(gdst + 32 * b, aie::mul(qf, (float)ds[b]).to_vector<bf16>());
      }
    }
  }
}

struct Locks {
  unsigned k_full, k_done, rope_free, rope_full;
};

} // namespace qk_norm_rope_q8

using namespace qk_norm_rope_q8;

static_assert(Q_SLOTS == 2 && ROPE_SLOTS == 2 && HEAD_DIM % 256 == 0);
static_assert(W_PIECES * ROPE_DIM == HEAD_DIM && K_HDR_ROWS == K_HDR_PARAM_ROWS + W_PIECES);
static_assert(K_BATCH <= MAX_HEADS && K_BATCH <= K_SLOTS && K_BATCH <= ROPE_SLOTS_K);

extern "C" void qk_norm_rope_q8_init(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" void qrq8_q(bf16 *qa0, bf16 *qa1, bf16 *w, bf16 *ro0, bf16 *ro1, const int32_t *rtp, int32_t *pp,
                       int32_t r, int32_t q_full, int32_t q_free, int32_t rope_free, int32_t rope_full) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  bf16 *const qa[Q_SLOTS] = {qa0, qa1};
  bf16 *const ro[ROPE_SLOTS] = {ro0, ro1};
  const Locks lk{(unsigned)q_full, (unsigned)q_free, (unsigned)rope_free, (unsigned)rope_full};
  int slot = pp[PP_IDX_SLOT], rope = pp[PP_IDX_ROPE];
  for (int i = 0; i < W_PIECES; i++) {
    acquire_greater_equal(ro[rope], lk.rope_full, 1);
    copy_piece(w + i * ROPE_DIM, ro[rope]);
    release(ro[rope], lk.rope_free, 1);
    rope = next_slot(rope, ROPE_SLOTS);
  }
  const int rows = rtp[RTP_IDX_ROW_COUNT];
  int i = r - pp[PP_IDX_PHASE];
  if (i < 0)
    i += Q_CORES;
  for (; i < rows; i += Q_CORES) {
    acquire_greater_equal(ro[rope], lk.rope_full, 1);
    acquire_greater_equal(qa[slot], lk.k_full, 1);
    deq_q8_inplace(qa[slot], (const uint8_t *)(qa[slot] + Q_Q8_OFFSET), Q_HEADS, Q8_ROW_BYTES);
    norm_rope<Q_HEADS>(qa[slot], w, ro[rope], Q_HEADS);
    release(ro[rope], lk.rope_free, 1);
    release(qa[slot], lk.k_done, 1);
    slot = next_slot(slot, Q_SLOTS);
    rope = next_slot(rope, ROPE_SLOTS);
  }
  const int phase = r - (i - rows);
  pp[PP_IDX_PHASE] = phase < 0 ? phase + Q_CORES : phase;
  pp[PP_IDX_SLOT] = slot;
  pp[PP_IDX_ROPE] = rope;
}

static void bd_words(const int32_t *param, const int32_t *rtp, int32_t *bdw) {
  const uint64_t pos = (uint32_t)param[PARAM_IDX_POS], kv_rows = (uint32_t)rtp[RTP_IDX_KV_ROWS];
  const int64_t rope_pos = (int64_t)param[PARAM_IDX_POS] + param[PARAM_IDX_ROPE_OFFSET];
  const int32_t row0 = rtp[RTP_IDX_ROW0];
  const uint64_t row = pos + (uint32_t)row0;
  bd_address(bdw + BDW_IDX_ROPE, rtp + RTP_IDX_ROPE_BD, (uint64_t)(rope_pos + row0) * ROPE_DIM * sizeof(bf16));
  for (int i = 0; i < 2 * KV_HEADS; i++) {
    const int32_t *base = rtp + (i < KV_HEADS ? RTP_IDX_K_BD : RTP_IDX_V_BD);
    const uint64_t head = i < KV_HEADS ? i : i - KV_HEADS;
    bd_address(bdw + BDW_IDX_OUT + 2 * i, base, (head * kv_rows + row) * Q8_ROW_BYTES);
  }
}

extern "C" void qrq8_kv(bf16 *ka, bf16 *w, bf16 *ro, const int32_t *rtp, int32_t *bdw, int32_t *pp, int32_t k_full,
                        int32_t k_free, int32_t rope_free, int32_t rope_full, int32_t bdw_lock) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const Locks lk{(unsigned)k_full, (unsigned)k_free, (unsigned)rope_free, (unsigned)rope_full};
  int slot = pp[PP_IDX_SLOT], rope = pp[PP_IDX_ROPE];
  acquire_greater_equal(ro, lk.rope_full, K_HDR_ROWS);
  bd_words((const int32_t *)(ro + rope * ROPE_DIM), rtp, bdw);
  release(bdw, (unsigned)bdw_lock, 1);
  for (int i = 0; i < K_HDR_ROWS; i++) {
    if (i >= K_HDR_PARAM_ROWS)
      copy_piece(w + (i - K_HDR_PARAM_ROWS) * ROPE_DIM, ro + rope * ROPE_DIM);
    rope = next_slot(rope, ROPE_SLOTS_K);
  }
  release(ro, lk.rope_free, K_HDR_ROWS);
  const int rows = rtp[RTP_IDX_ROW_COUNT];
  for (int j = 0; j < KV_HEADS * rows;) {
    const int b = std::min(std::min(KV_HEADS * rows - j, K_BATCH), std::min(K_SLOTS - slot, ROPE_SLOTS_K - rope));
    bf16 *x = ka + slot * HEAD_DIM, *cs = ro + rope * ROPE_DIM;
    acquire_greater_equal(x, lk.k_full, b);
    acquire_greater_equal(cs, lk.rope_full, b);
    deq_q8_inplace(x, (const uint8_t *)(x + HEAD_Q8_OFFSET), b, 2 * HEAD_DIM);
    norm_rope<1>(x, w, cs, b);
    release(cs, lk.rope_free, b);
    put_bf16_as_q8_ms(x, b * (HEAD_DIM / Q8_GRP), 0);
    release(x, lk.k_done, b);
    j += b;
    slot += b;
    rope += b;
    if (slot == K_SLOTS)
      slot = 0;
    if (rope == ROPE_SLOTS_K)
      rope = 0;
  }
  constexpr int V_BEATS = Q8_ROW_BYTES / 32; // 9 x v8int32 per head
  for (int j = 0; j < KV_HEADS * rows;) {
    const int b = std::min(KV_HEADS * rows - j, K_SLOTS - slot);
    bf16 *x = ka + slot * HEAD_DIM;
    const int32_t last = (j + b == KV_HEADS * rows) ? 1 : 0;
    acquire_greater_equal(x, lk.k_full, b);
    for (int h = 0; h < b; ++h) {
      const v8int32 *vp = (const v8int32 *)(x + h * HEAD_DIM + HEAD_Q8_OFFSET);
      for (int i = 0; i < V_BEATS - 1; ++i)
        put_ms(vp[i], 0);
      put_ms(vp[V_BEATS - 1], (h == b - 1) ? last : 0);
    }
    release(x, lk.k_done, b);
    j += b;
    slot += b;
    if (slot == K_SLOTS)
      slot = 0;
  }
  pp[PP_IDX_SLOT] = slot;
  pp[PP_IDX_ROPE] = rope;
}
