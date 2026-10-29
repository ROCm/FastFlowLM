//===- gdn_decode.cc - a linear layer's middle for one decode token -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call: this core's v heads h0 + 4 i, i < nh (gdn_decode_design.h; nh,
// h0 constants of the design). Decay and beta of each head from x (decode_block
// gdn.cc's ab_finish), then per head:
//   conv1d + SiLU of its q, k, v channels (conv1d app's arithmetic)
//   decode_block's streaming step (gdn_stream.hpp) on q, k l2-normed, rounded
//   to bf16 (q also times bf16(1/sqrt(128))):
//     S slabs in on S2MM 0, a ring of 3;  S' out on the core stream
//     A(0) ; [B(0)|A(1)] ; [B(1)|A(2)] ; [B(2)|A(3)] ; B(3)
//   y = bf16(rmsnorm_128(o) ssm_norm silu(z)) (rms app's gated arithmetic)
//   y, then this core's share of the new conv state, on the stream.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "gdn_decode_design.h"
#include "gdn_stream.hpp"

typedef bfloat16 bf16;
using namespace gdns;


static constexpr float L2_EPS = 1e-6f;
// bf16(1 / sqrt(128)), as aie2p rounds it.
static constexpr float Q_SCALE = 0.08837890625f;

typedef aie::vector<float, 32> v32f;
typedef aie::accum<accfloat, 32> accf32;

// AIE4 has no vector exp / log: 2^t from mul / add, ln(1 + e) as a series.
/// 2^t for t <= 0, clamped to -126 (rel err ~2e-7).
static inline __attribute__((always_inline)) v32f exp2_neg(v32f t) {
  constexpr float kRound = 12582912.0f; // 1.5 * 2^23
  t = aie::max(t, -126.0f);
  v32f m = aie::add(t, kRound);
  v32f f = aie::sub(t, aie::sub(m, kRound));
  v32f n127 = aie::sub(m, kRound - 127.0f);
  v32f p2n = aie::vector_cast<float>(aie::to_fixed<int32>(n127, 23));
  accf32 h(aie::broadcast<float, 32>(1.5403530e-4f));
  for (float c : {1.3333558e-3f, 9.6181291e-3f, 5.5504109e-2f, 0.24022651f, 0.69314718f, 1.0f})
    h = aie::mac(accf32(aie::broadcast<float, 32>(c)), h.to_vector<float>(), f);
  return aie::mul(h.to_vector<float>(), p2n).to_vector<float>();
}

/// 1 / d for d in [1, 2]: linear guess, three Newton steps.
static inline __attribute__((always_inline)) v32f recip_1_2(v32f d) {
  accf32 a(aie::broadcast<float, 32>(24.0f / 17.0f));
  v32f r = aie::msc(a, d, 8.0f / 17.0f).to_vector<float>();
  for (int i = 0; i < 3; i++) {
    accf32 two(aie::broadcast<float, 32>(2.0f));
    r = aie::mul(r, aie::msc(two, d, r).to_vector<float>()).to_vector<float>();
  }
  return r;
}

static inline __attribute__((always_inline)) v32f round_bf16(v32f x) {
  accf32 a;
  a.from_vector(x);
  a.from_vector(a.to_vector<bf16>());
  return a.to_vector<float>();
}

/// decay = exp(A softplus(bf16(a) + dt_bias)), beta = sigmoid(bf16(b)), with
/// e = exp(-|x|): softplus(x) = max(x, 0) + ln(1 + e), ln(1 + e) = 2 atanh(s)
/// for s = e / (2 + e) <= 1/3; sigmoid(x) = 1 / (1 + e), times e if x < 0.
/// ab_in: [a | b | A | dt_bias][32 heads] -> ab_out: [decay | beta][32].
static void ab_finish(const float *restrict ab_in, float *restrict ab_out) {
  constexpr float kLog2e = 1.44269504f;
  const v32f x = aie::add(round_bf16(aie::load_v<32>(ab_in)), aie::load_v<32>(ab_in + 96));
  const v32f e = exp2_neg(aie::mul(aie::abs(x), -kLog2e).to_vector<float>());
  const v32f half = aie::mul(e, 0.5f).to_vector<float>();
  const v32f s = aie::mul(half, recip_1_2(aie::add(half, 1.0f))).to_vector<float>();
  const v32f s2 = aie::mul(s, s).to_vector<float>();
  accf32 p(aie::broadcast<float, 32>(1.0f / 11));
  for (float c : {1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f})
    p = aie::mac(accf32(aie::broadcast<float, 32>(c)), p.to_vector<float>(), s2);
  const v32f ln1p = aie::mul(aie::mul(p.to_vector<float>(), s).to_vector<float>(), 2.0f).to_vector<float>();
  const v32f softplus = aie::add(aie::max(x, 0.0f), ln1p);
  const v32f t = aie::mul(aie::mul(softplus, aie::load_v<32>(ab_in + 64)).to_vector<float>(), kLog2e)
                     .to_vector<float>();
  aie::store_v(ab_out, exp2_neg(t));

  const v32f b = round_bf16(aie::load_v<32>(ab_in + 32));
  const v32f eb = exp2_neg(aie::mul(aie::abs(b), -kLog2e).to_vector<float>());
  const v32f r = recip_1_2(aie::add(eb, 1.0f));
  aie::store_v(ab_out + 32, aie::select(r, aie::mul(eb, r).to_vector<float>(), aie::lt(b, 0.0f)));
}


static constexpr int32 RCP_MAGIC = 0x7EF311C7;
static constexpr float EXP2_BIAS = 895.001f;
static constexpr float EXP2_CLAMP = 64.0f;

/// y = silu(st0 w0 + st1 w1 + st2 w2 + raw w3) over 256 channels, rows of a
/// channel set (raw, state 0..2, w 0..3) GD_ROW_CH apart; the conv1d app's
/// arithmetic (fp32 sum, VEXP2 SiLU with a cubic reciprocal step).
static __attribute__((noinline)) void conv_silu(bf16 *restrict y, const bf16 *restrict rows) {
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>(RCP_MAGIC);
  accf32 one, bias;
  one.from_vector(aie::broadcast<float, 32>(1.0f));
  bias.from_vector(aie::broadcast<float, 32>(EXP2_BIAS));
  constexpr int RC = GD_ROW_CH;
  for (int c = 0; c < RC; c += 32)
    chess_prepare_for_pipelining chess_loop_range(RC / 32, RC / 32) {
      accf32 acc = aie::mul(aie::load_v<32>(rows + RC + c), aie::load_v<32>(rows + 4 * RC + c));
      acc = aie::mac(acc, aie::load_v<32>(rows + 2 * RC + c), aie::load_v<32>(rows + 5 * RC + c));
      acc = aie::mac(acc, aie::load_v<32>(rows + 3 * RC + c), aie::load_v<32>(rows + 6 * RC + c));
      acc = aie::mac(acc, aie::load_v<32>(rows + c), aie::load_v<32>(rows + 7 * RC + c));
      const v32f v = acc.to_vector<float>();
      v32f t = aie::mac(bias, v, -1.4426950408889634f).to_vector<float>();
      t = aie::max(aie::min(t, EXP2_BIAS + EXP2_CLAMP), EXP2_BIAS - EXP2_CLAMP);
      accf32 e(::exp2_bf20_hw((v32accfloat)accf32(t)));
      const v32f d = aie::add(e, one).to_vector<float>();
      v32f r = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
      e = aie::msc(one, d, r);
      const v32f eps = e.to_vector<float>();
      e = aie::mac(e, eps, eps);
      accf32 ra;
      ra.from_vector(r);
      r = aie::mac(ra, r, e.to_vector<float>()).to_vector<float>();
      aie::store_v(y + c, aie::mul(v, r).to_vector<bf16>());
    }
}

/// y = bf16(((o w) s) silu(z)), s = 1 / rms(o) over 128, silu(z) = relu(z) -
/// |z| e / (1 + e), e = exp(-|z|) (the rms app's gated arithmetic).
static __attribute__((noinline)) void gated_norm(bf16 *restrict y, const bf16 *restrict o,
                                                 const bf16 *restrict z, const bf16 *restrict w) {
  constexpr float kRound = 12582912.0f; // 1.5 * 2^23
  accf32 sa = aie::zeros<accfloat, 32>();
  for (int i = 0; i < GD_DV; i += 32) chess_unroll_loop(*) {
    const aie::vector<bf16, 32> v = aie::load_v<32>(o + i);
    sa = aie::mac(sa, v, v);
  }
  const float s = aie::invsqrt(aie::reduce_add(sa.to_vector<float>()) * (1.0f / GD_DV) + GD_RN_EPS);
  for (int i = 0; i < GD_DV; i += 32)
    chess_prepare_for_pipelining chess_loop_range(GD_DV / 32, GD_DV / 32) {
      const v32f zf = aie::mul(aie::load_v<32>(z + i), bf16(1.0f)).to_vector<float>();
      v32f t = aie::mul(aie::abs(zf), -1.44269504f).to_vector<float>();
      t = aie::max(t, -126.0f);
      const v32f m = aie::add(t, kRound);
      const v32f f = aie::sub(t, aie::sub(m, kRound));
      const v32f k127 = aie::sub(m, kRound - 127.0f);
      const v32f p2k = aie::vector_cast<float>(aie::to_fixed<int32>(k127, 23));
      accf32 h(aie::broadcast<float, 32>(0.0096181291f));
      for (float c : {0.0555041087f, 0.2402265070f, 0.6931471806f, 1.0f})
        h = aie::mac(accf32(aie::broadcast<float, 32>(c)), h.to_vector<float>(), f);
      const v32f ev = aie::mul(h.to_vector<float>(), p2k).to_vector<float>();
      // 1 / (1 + e), e in [0, 1]: linear guess, two Newton steps
      const v32f d = aie::add(ev, 1.0f);
      accf32 g0(aie::broadcast<float, 32>(24.0f / 17.0f));
      v32f r = aie::msc(g0, d, 8.0f / 17.0f).to_vector<float>();
      for (int k = 0; k < 2; k++) {
        accf32 two(aie::broadcast<float, 32>(2.0f));
        r = aie::mul(r, aie::msc(two, d, r).to_vector<float>()).to_vector<float>();
      }
      const v32f er = aie::mul(ev, r).to_vector<float>();
      accf32 a(aie::max(zf, 0.0f));
      const v32f g = aie::msc(a, aie::abs(zf), er).to_vector<float>();
      const v32f p = aie::mul(aie::load_v<32>(o + i), aie::load_v<32>(w + i)).to_vector<float>();
      const v32f q = aie::mul(p, s).to_vector<float>();
      aie::store_v(y + i, aie::mul(q, g).to_vector<bf16>());
    }
}

/// n stream words (64 B each) from src.
static __attribute__((noinline)) void put_words(const bf16 *restrict src, int n) {
  for (int j = 0; j < n; ++j)
    chess_prepare_for_pipelining chess_loop_range(2, ) {
      const aie::vector<bf16, 32> v = aie::load_v<32>(src + j * 32);
      put_ms(v16int32(v.cast_to<int32_t>()), false);
    }
}

/// KF, QF: the head's normed k and q as fp32; returns k . q.
static GDN_INLINE float head_setup(const bf16 *restrict q, const bf16 *restrict k, float *restrict KF,
                                   float *restrict QF) {
  accf sq = aie::zeros<accfloat, R>(), sk = sq;
  for (unsigned i = 0; i < DK / R; ++i) chess_unroll_loop(*) {
    sq = aie::mac_square(sq, aie::load_v<R>(q + i * R));
    sk = aie::mac_square(sk, aie::load_v<R>(k + i * R));
  }
  const float iq = aie::invsqrt(aie::reduce_add(sq.to_vector<float>()) + L2_EPS);
  const float ik = aie::invsqrt(aie::reduce_add(sk.to_vector<float>()) + L2_EPS);
  accf d = aie::zeros<accfloat, R>();
  for (unsigned i = 0; i < DK / R; ++i) chess_unroll_loop(*) {
    accf qa, ka;
    qa.from_vector(aie::load_v<R>(q + i * R));
    ka.from_vector(aie::load_v<R>(k + i * R));
    const vo qr = aie::mul(qa.to_vector<float>(), iq).to_vector<bf16>();
    qa.from_vector(aie::mul(qr, bf16(Q_SCALE)).to_vector<bf16>());
    ka.from_vector(aie::mul(ka.to_vector<float>(), ik).to_vector<bf16>());
    const vf qn = qa.to_vector<float>(), kn = ka.to_vector<float>();
    aie::store_v(QF + i * R, qn);
    aie::store_v(KF + i * R, kn);
    d = aie::mac(d, kn, qn);
  }
  return aie::reduce_add(d.to_vector<float>());
}

/// The next slab of the ring, once the DMA has filled it.
static GDN_INLINE const float *take_slab(const float *ring, unsigned &next) {
  acquire_greater_equal(GD_LK_S_CONS + GD_LOCK_BASE, 1);
  const float *S = ring + next * GD_SLAB_WORDS;
  next = next == GD_SLABS - 1 ? 0 : next + 1;
  return S;
}

extern "C" void gdn_decode(const bf16 *restrict in, const bf16 *restrict w, const float *restrict ring,
                           float *restrict scr, int32_t nh, int32_t h0) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  float *ab_in = scr + GD_SCR_AB, *ab_out = scr + GD_SCR_DB;
  bf16 *o = (bf16 *)(scr + GD_SCR_O), *qkc = (bf16 *)(scr + GD_SCR_QK), *vc = (bf16 *)(scr + GD_SCR_V);
  bf16 *y = (bf16 *)(scr + GD_SCR_Y);
  const bf16 *x = in, *norm = in + 2 * GD_X_WORDS;
  const bf16 *qk_rows = in + 2 * GD_IN_QK, *v_rows = qk_rows + nh * GD_QK_ROWS * GD_ROW_CH;
  const int odd = h0 & 1; // v head h0 + 4i is the pair's second: its v is the upper 128 of the pair's 256
  acquire_greater_equal(GD_LK_W_CONS + GD_LOCK_BASE, 1);
  acquire_greater_equal(GD_LK_IN_CONS + GD_LOCK_BASE, 1);

  // a | b = x [W_alpha | W_beta] of each head, fp32 sums
  for (int i = 0; i < 128; i += 32)
    aie::store_v(ab_in + i, aie::zeros<float, 32>());
  for (int i = 0; i < nh; i++) chess_loop_range(1, GD_NH_MAX) {
    const bf16 *wa = w + i * 2 * GD_ABW_WORDS, *wb = wa + GD_D;
    accf32 a = aie::zeros<accfloat, 32>(), b = a;
    for (int k = 0; k < GD_D; k += 32)
      chess_prepare_for_pipelining chess_loop_range(GD_D / 32, GD_D / 32) {
        const aie::vector<bf16, 32> xv = aie::load_v<32>(x + k);
        a = aie::mac(a, xv, aie::load_v<32>(wa + k));
        b = aie::mac(b, xv, aie::load_v<32>(wb + k));
      }
    ab_in[i] = aie::reduce_add(a.to_vector<float>());
    ab_in[32 + i] = aie::reduce_add(b.to_vector<float>());
    ab_in[64 + i] = ((const float *)wa)[GD_ABW_A];
    ab_in[96 + i] = ((const float *)wa)[GD_ABW_DT];
  }
  ab_finish(ab_in, ab_out);

  unsigned next = 0;
  for (int i = 0; i < nh; ++i) chess_loop_range(1, GD_NH_MAX) {
    const bf16 *qr = qk_rows + i * GD_QK_ROWS * GD_ROW_CH, *vr = v_rows + i * GD_V_ROWS * GD_ROW_CH;
    conv_silu(qkc, qr);
    conv_silu(vc, vr);
    alignas(128) float KF[DK], QF[DK];
    Head hd;
    hd.kq = head_setup(qkc, qkc + GD_DK, KF, QF);
    hd.a = ab_out[i];
    hd.b = ab_out[32 + i];
    hd.ab = hd.a * hd.b;
    const bf16 *vh = vc + odd * GD_DV;

    const float *SA = take_slab(ring, next);
    WZ wz = phase_a(SA, KF, QF);
    for (unsigned s = 0; s < NUM_SLABS - 1; ++s) chess_loop_range(NUM_SLABS - 1, NUM_SLABS - 1) {
      const float *SB = SA;
      const UO r = u_and_o(wz, vh, s, hd);
      aie::store_v(o + s * R, r.o);
      SA = take_slab(ring, next);
      wz = phase_ab_put(SB, SA, KF, QF, hd.a, r.u);
      release(GD_LK_S_PROD + GD_LOCK_BASE, 1);
    }
    const UO r = u_and_o(wz, vh, NUM_SLABS - 1, hd);
    aie::store_v(o + (NUM_SLABS - 1) * R, r.o);
    phase_b_put(SA, KF, hd.a, r.u);
    release(GD_LK_S_PROD + GD_LOCK_BASE, 1);

    gated_norm(y, o, vr + 8 * GD_ROW_CH + odd * GD_DV, norm);
    put_words(y, GD_DV / 32);
    // the new conv state is the last 3 rows of [state; raw]: state 1, 2, raw
    // (even core: the pair's q|k, odd core: the pair's v)
    const bf16 *sr = odd ? vr : qr;
    put_words(sr + 2 * GD_ROW_CH, 2 * GD_ROW_CH / 32);
    put_words(sr, GD_ROW_CH / 32);
  }
}
