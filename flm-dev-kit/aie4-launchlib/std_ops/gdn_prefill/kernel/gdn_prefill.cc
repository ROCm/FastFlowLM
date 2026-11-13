//===- gdn_prefill.cc - the gated delta rule over L tokens, the units of one core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch: L = rtp[RTP_IDX_L] tokens on nr units. Unit j is v
// head head0 + j HEAD_STEP; its v columns start at bf16 vcol of a v token
// (nr, head0, vcol are constants of the design). For each unit, the state S [DK k][VC v] fp32
// comes in as two halves of LANES columns (in two banks). Then for each
// block of T tokens and each token t:
//
//   q, k   = l2norm(q), l2norm(k) (bf16);  q = bf16(q Q_SCALE)
//   u      = beta v - (beta decay) (S^T k)
//   S      = decay S + k u^T
//   o      = S^T q
//
// with decay = exp(A softplus(a + dt_bias)), beta = sigmoid(b). The kernel
// makes S^T k of token t + 1 while token t changes S. In a unit S = c S~
// (one MAC for each element of the update). The kernel folds c into S~ when
// c gets small. After the last o block of a unit, the state (times c) goes
// out in S_SLOTS output slots.
//
// The first input block of a launch is the pre block: its ab part has A and
// dt_bias of each v head (PRE_STRIDE words for each head).
//
// The kernel does the s, in and out locks (iron/gdn_prefill_design.py gives
// the lock values as arguments). pp[PP_IDX_S], pp[PP_IDX_IN] and
// pp[PP_IDX_OUT] are the slots of the next state unit, input block and
// output slot. The numbers come from gdn_prefill_params.hpp, which
// gdn_prefill_design.py --header makes (read-only).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "gdn_prefill_params.hpp"

namespace gdn_prefill {

using bf16 = bfloat16;
using vf = aie::vector<float, LANES>;
using accf = aie::accum<accfloat, LANES>;

constexpr int BF16_PER_WORD = 2;
constexpr int QK_STEP = BF16_PER_WORD * QK_WORDS / T; // bf16 of a token in the q|k part
constexpr int V_STEP = BF16_PER_WORD * V_WORDS / T;   // bf16 of a token in the v part
constexpr int AB_STEP = BF16_PER_WORD * AB_WORDS / T; // bf16 of a token in the ab part
constexpr int K_OFF = DK;                             // bf16 of k in a q|k token
constexpr int B_OFF = V_HEADS;                        // bf16 of b in an ab token
constexpr int TAB_DECAY = 0, TAB_BETA = LANES, TAB_INV_DECAY = 2 * LANES;
constexpr float LOG2E = 1.44269504f;

// AIE4 has no vector exp or log: 2^t from mul and add, ln(1 + e) as a series.
/// 2^t for t in [-126, 126] (clamped; relative error 2e-7).
inline __attribute__((always_inline)) vf exp2_c(vf t) {
  constexpr float ROUND = 12582912.0f; // 1.5 2^23
  t = aie::min(aie::max(t, -126.0f), 126.0f);
  const vf m = aie::add(t, ROUND);
  const vf f = aie::sub(t, aie::sub(m, ROUND));
  const vf n127 = aie::sub(m, ROUND - 127.0f);
  const vf p2n = aie::vector_cast<float>(aie::to_fixed<int32>(n127, 23));
  accf h(aie::broadcast<float, LANES>(1.5403530e-4f));
  for (float c : {1.3333558e-3f, 9.6181291e-3f, 5.5504109e-2f, 0.24022651f, 0.69314718f, 1.0f})
    h = aie::mac(accf(aie::broadcast<float, LANES>(c)), h.to_vector<float>(), f);
  return aie::mul(h.to_vector<float>(), p2n).to_vector<float>();
}

/// 1 / d for d in [1, 2]: a linear guess, then three Newton steps.
inline __attribute__((always_inline)) vf recip_1_2(vf d) {
  accf a(aie::broadcast<float, LANES>(24.0f / 17.0f));
  vf r = aie::msc(a, d, 8.0f / 17.0f).to_vector<float>();
  for (int i = 0; i < 3; i++) {
    accf two(aie::broadcast<float, LANES>(2.0f));
    r = aie::mul(r, aie::msc(two, d, r).to_vector<float>()).to_vector<float>();
  }
  return r;
}

/// The gate table (decay, beta, 1 / decay; one lane for each token) from
/// scr[SCR_A], scr[SCR_B]: decay = exp(A softplus(a + dt_bias)),
/// beta = sigmoid(b). With e = exp(-|x|): softplus(x) = max(x, 0) + ln(1 + e),
/// ln(1 + e) = 2 atanh(s) for s = e / (2 + e) <= 1/3; sigmoid(x) = 1 / (1 + e),
/// times e if x < 0.
__attribute__((noinline)) void ab_finish(float A, float dt_bias, float *restrict scr) {
  float *tab = scr + SCR_TAB;
  const vf x = aie::add(aie::load_v<LANES>(scr + SCR_A), dt_bias);
  const vf e = exp2_c(aie::mul(aie::abs(x), -LOG2E).to_vector<float>());
  const vf half = aie::mul(e, 0.5f).to_vector<float>();
  const vf s = aie::mul(half, recip_1_2(aie::add(half, 1.0f))).to_vector<float>();
  const vf s2 = aie::mul(s, s).to_vector<float>();
  accf p(aie::broadcast<float, LANES>(1.0f / 11));
  for (float c : {1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f})
    p = aie::mac(accf(aie::broadcast<float, LANES>(c)), p.to_vector<float>(), s2);
  const vf ln1p = aie::mul(aie::mul(p.to_vector<float>(), s).to_vector<float>(), 2.0f).to_vector<float>();
  const vf softplus = aie::add(aie::max(x, 0.0f), ln1p);
  const vf t = aie::mul(softplus, A * LOG2E).to_vector<float>();
  aie::store_v(tab + TAB_DECAY, exp2_c(t));
  aie::store_v(tab + TAB_INV_DECAY, exp2_c(aie::neg(t)));

  const vf b = aie::load_v<LANES>(scr + SCR_B);
  const vf eb = exp2_c(aie::mul(aie::abs(b), -LOG2E).to_vector<float>());
  const vf r = recip_1_2(aie::add(eb, 1.0f));
  aie::store_v(tab + TAB_BETA, aie::select(r, aie::mul(eb, r).to_vector<float>(), aie::lt(b, 0.0f)));
}

/// 1 / sqrt(sum x^2 + eps) of q and k of each token of a block, before the
/// token loop.
__attribute__((noinline)) void inv_norms(const bf16 *restrict q, const bf16 *restrict k, int ntok,
                                         float *restrict iq, float *restrict ik) {
#pragma clang loop min_iteration_count(1)
  for (int t = 0; t < ntok; t++) {
    accf sq = aie::zeros<accfloat, LANES>();
    accf sk = aie::zeros<accfloat, LANES>();
#pragma unroll
    for (int i = 0; i < DK / LANES; i++) {
      sq = aie::mac_square(sq, aie::load_v<LANES>(q + t * QK_STEP + i * LANES));
      sk = aie::mac_square(sk, aie::load_v<LANES>(k + t * QK_STEP + i * LANES));
    }
    iq[t] = aie::invsqrt(aie::reduce_add(sq.to_vector<float>()) + L2_EPS);
    ik[t] = aie::invsqrt(aie::reduce_add(sk.to_vector<float>()) + L2_EPS);
  }
}

/// y = bf16(x inv) as fp32.
inline __attribute__((always_inline)) void normed(const bf16 *restrict x, float inv, float *restrict y) {
#pragma unroll
  for (int i = 0; i < DK / LANES; i++) {
    accf a;
    a.from_vector(aie::load_v<LANES>(x + i * LANES));
    a.from_vector(aie::mul(a.to_vector<float>(), inv).to_vector<bf16>());
    aie::store_v(y + i * LANES, a.to_vector<float>());
  }
}

/// normed() of a q, also times bf16(Q_SCALE) and rounded again, and of a k.
inline __attribute__((always_inline)) void normed_qk(const bf16 *restrict q, float iq, const bf16 *restrict k,
                                                     float ik, float *restrict qy, float *restrict ky) {
#pragma unroll
  for (int i = 0; i < DK / LANES; i++) {
    accf a, b;
    a.from_vector(aie::load_v<LANES>(q + i * LANES));
    b.from_vector(aie::load_v<LANES>(k + i * LANES));
    const aie::vector<bf16, LANES> r = aie::mul(a.to_vector<float>(), iq).to_vector<bf16>();
    a.from_vector(aie::mul(r, bf16(Q_SCALE)).to_vector<bf16>());
    b.from_vector(aie::mul(b.to_vector<float>(), ik).to_vector<bf16>());
    aie::store_v(qy + i * LANES, a.to_vector<float>());
    aie::store_v(ky + i * LANES, b.to_vector<float>());
  }
}

// Peano: the row loops step pointers (an index costs a serial address chain).
// A token loop reads each state row through lo / hi and writes it back
// through wlo / whi (the same rows, both restrict): with one pointer the
// store of row i orders before the load of row i + 1 and the loop runs at
// II 9 or more. Each iteration still reads row i before it writes row i.
// token_step_scaled reads x from memory each row, at xp + i xstep with
// xstep = 0: held in two vector registers it leaves the pipeliner none to
// spare (8 in all) and the loop ran at II 11 (now 6, as Chess, which keeps x
// in an accumulator register).

/// S^T k, both halves.
__attribute__((noinline)) void state_dot_k(const float *restrict lo, const float *restrict hi,
                                           const float *restrict k, vf &sk0, vf &sk1) {
  accf a0 = aie::zeros<accfloat, LANES>();
  accf a1 = aie::zeros<accfloat, LANES>();
#pragma clang loop min_iteration_count(DK)
  for (int i = 0; i < DK; i++, lo += LANES, hi += LANES) {
    const float kk = *k++;
    a0 = aie::mac(a0, aie::load_v<LANES>(lo), kk);
    a1 = aie::mac(a1, aie::load_v<LANES>(hi), kk);
  }
  sk0 = a0.to_vector<float>();
  sk1 = a1.to_vector<float>();
}

/// One token: S = decay S + k u^T, o = S^T q, sk = S^T k_next. (Run when the
/// scale folds: u stays in registers, the loop is MAC-bound at 8 MACs a row.)
__attribute__((noinline)) void token_step(float *restrict wlo, float *restrict whi, const float *restrict lo,
                                          const float *restrict hi, const float *restrict q,
                                          const float *restrict k, const float *restrict kn, vf u0, vf u1,
                                          float decay, vf &o0, vf &o1, vf &sk0, vf &sk1) {
  accf ao0 = aie::zeros<accfloat, LANES>(), ao1 = ao0, ak0 = ao0, ak1 = ao0;
#pragma clang loop min_iteration_count(DK)
  for (int i = 0; i < DK; i++, lo += LANES, hi += LANES, wlo += LANES, whi += LANES) {
    accf n0 = aie::mul(aie::load_v<LANES>(lo), decay);
    accf n1 = aie::mul(aie::load_v<LANES>(hi), decay);
    const float kk = *k++, qq = *q++, kx = *kn++;
    n0 = aie::mac(n0, u0, kk);
    n1 = aie::mac(n1, u1, kk);
    const vf s0 = n0.to_vector<float>();
    const vf s1 = n1.to_vector<float>();
    aie::store_v(wlo, s0);
    aie::store_v(whi, s1);
    ao0 = aie::mac(ao0, s0, qq);
    ao1 = aie::mac(ao1, s1, qq);
    ak0 = aie::mac(ak0, s0, kx);
    ak1 = aie::mac(ak1, s1, kx);
  }
  o0 = ao0.to_vector<float>();
  o1 = ao1.to_vector<float>();
  sk0 = ak0.to_vector<float>();
  sk1 = ak1.to_vector<float>();
}

/// The same with the decay held in the scale: S~ += k x^T, x = xp [2 LANES].
__attribute__((noinline)) void token_step_scaled(float *restrict wlo, float *restrict whi, const float *restrict lo,
                                                 const float *restrict hi, const float *restrict q,
                                                 const float *restrict k, const float *restrict kn,
                                                 const float *restrict xp, int xstep, vf &o0, vf &o1, vf &sk0,
                                                 vf &sk1) {
  accf ao0 = aie::zeros<accfloat, LANES>(), ao1 = ao0, ak0 = ao0, ak1 = ao0;
#pragma clang loop min_iteration_count(DK)
  for (int i = 0; i < DK; i++, lo += LANES, hi += LANES, wlo += LANES, whi += LANES, xp += xstep) {
    accf n0, n1;
    n0.from_vector(aie::load_v<LANES>(lo));
    n1.from_vector(aie::load_v<LANES>(hi));
    const float kk = *k++, qq = *q++, kx = *kn++;
    n0 = aie::mac(n0, aie::load_v<LANES>(xp), kk);
    n1 = aie::mac(n1, aie::load_v<LANES>(xp + LANES), kk);
    const vf s0 = n0.to_vector<float>();
    const vf s1 = n1.to_vector<float>();
    aie::store_v(wlo, s0);
    aie::store_v(whi, s1);
    ao0 = aie::mac(ao0, s0, qq);
    ao1 = aie::mac(ao1, s1, qq);
    ak0 = aie::mac(ak0, s0, kx);
    ak1 = aie::mac(ak1, s1, kx);
  }
  o0 = ao0.to_vector<float>();
  o1 = ao1.to_vector<float>();
  sk0 = ak0.to_vector<float>();
  sk1 = ak1.to_vector<float>();
}

/// The scale of the state of a unit, S = c S~, and 1 / c.
struct Scale {
  float c = 1.0f, cinv = 1.0f;
};

/// ntok tokens of one block on the state of a unit. q, k of token t at
/// qk + t QK_STEP (k at + K_OFF), its v at v + t V_STEP, its o row at
/// o + t VC.
__attribute__((noinline)) void run_tokens(float *restrict lo, float *restrict hi, Scale &sc, const bf16 *q,
                                          const bf16 *v, int ntok, bf16 *o, float *scr) {
  const bf16 *k = q + K_OFF;
  float *qf = scr + SCR_Q, *kb = scr + SCR_K, *inv_q = scr + SCR_IQ, *inv_k = scr + SCR_IK;
  const float *tab = scr + SCR_TAB;
  alignas(128) float xs[2 * LANES]; // x of token_step_scaled
  inv_norms(q, k, ntok, inv_q, inv_k);

  // S~^T k of the first token; each token then makes the S~^T k of the next.
  int kp = 0;
  normed(k, inv_k[0], kb);
  vf sk0, sk1;
  state_dot_k(lo, hi, kb, sk0, sk1);

#pragma clang loop min_iteration_count(1)
  for (int t = 0; t < ntok; t++) {
    const float *kf = kb + kp * DK;
    kp ^= 1;
    float *knf = kb + kp * DK;
    // The next k of the last token is its own k: its S^T k is not used.
    const int tn = t + 1 < ntok ? t + 1 : t;
    normed_qk(q + t * QK_STEP, inv_q[t], k + tn * QK_STEP, inv_k[tn], qf, knf);

    // u = beta v - (beta decay) S^T k, with S^T k = c S~^T k
    const float decay = tab[TAB_DECAY + t], beta = tab[TAB_BETA + t];
    const float bd = beta * decay;
    const vf s0 = aie::mul(sk0, sc.c).to_vector<float>();
    const vf s1 = aie::mul(sk1, sc.c).to_vector<float>();
    accf a0, a1;
    a0.from_vector(aie::load_v<LANES>(v + t * V_STEP));
    a1.from_vector(aie::load_v<LANES>(v + t * V_STEP + LANES));
    accf u0 = aie::mul(a0.to_vector<float>(), beta);
    accf u1 = aie::mul(a1.to_vector<float>(), beta);
    u0 = aie::msc(u0, s0, bd);
    u1 = aie::msc(u1, s1, bd);

    // S = c' S~ + k u^T, c' = c decay: S~ += k (u / c')^T, or fold c' into S~
    const float c = sc.c * decay;
    vf o0, o1;
    if (c >= SCALE_MIN) {
      sc.cinv = sc.cinv * tab[TAB_INV_DECAY + t];
      sc.c = c;
      aie::store_v(xs, aie::mul(u0.to_vector<float>(), sc.cinv).to_vector<float>());
      aie::store_v(xs + LANES, aie::mul(u1.to_vector<float>(), sc.cinv).to_vector<float>());
      token_step_scaled(lo, hi, lo, hi, qf, kf, knf, xs, 0, o0, o1, sk0, sk1);
      o0 = aie::mul(o0, c).to_vector<float>();
      o1 = aie::mul(o1, c).to_vector<float>();
    } else {
      sc.c = sc.cinv = 1.0f;
      token_step(lo, hi, lo, hi, qf, kf, knf, u0.to_vector<float>(), u1.to_vector<float>(), c, o0, o1, sk0, sk1);
    }
    accf c0, c1;
    c0.from_vector(o0);
    c1.from_vector(o1);
    aie::store_v(o + t * VC, c0.to_vector<bf16>());
    aie::store_v(o + t * VC + LANES, c1.to_vector<bf16>());
  }
}

/// dst = src c, OUT_WORDS fp32.
__attribute__((noinline)) void scale_slot(float *restrict dst, const float *restrict src, float c) {
#pragma clang loop min_iteration_count(OUT_WORDS / LANES)
  for (int w = 0; w < OUT_WORDS / LANES; w++, dst += LANES, src += LANES)
    aie::store_v(dst, aie::mul(aie::load_v<LANES>(src), c).to_vector<float>());
}

/// The locks of the kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned s_prod, s_cons, in_prod, in_cons, out_prod, out_cons;
};

/// The L1 slots of a core and their ping-pong words.
struct Slots {
  float *s[2][2]; // [unit slot][low, high half]
  uint8_t *in[2];
  bf16 *out[2];
  int32_t *pp;
  const Locks &lk;

  /// Wait for the next state unit; give its low and high halves.
  void s_get(float *&lo, float *&hi) const {
    lo = s[pp[PP_IDX_S]][0];
    hi = s[pp[PP_IDX_S]][1];
    acquire_greater_equal(lo, lk.s_cons, 2); // the state locks count halves
  }
  /// Give back the state unit of s_get.
  void s_put() const {
    release(s[pp[PP_IDX_S]][0], lk.s_prod, 2);
    pp[PP_IDX_S] ^= 1;
  }
  /// Wait for the next input block.
  const uint8_t *in_get() const {
    acquire_greater_equal(in[pp[PP_IDX_IN]], lk.in_cons, 1);
    return in[pp[PP_IDX_IN]];
  }
  /// Give back the input block of in_get.
  void in_put() const {
    release(in[pp[PP_IDX_IN]], lk.in_prod, 1);
    pp[PP_IDX_IN] ^= 1;
  }
  /// Wait for a free output slot.
  bf16 *out_get() const {
    acquire_greater_equal(out[pp[PP_IDX_OUT]], lk.out_prod, 1);
    return out[pp[PP_IDX_OUT]];
  }
  /// Send the output slot of out_get.
  void out_put() const {
    release(out[pp[PP_IDX_OUT]], lk.out_cons, 1);
    pp[PP_IDX_OUT] ^= 1;
  }
};

/// One launch: L tokens on nr units.
void prefill(const Slots &sl, float *restrict scr, int L, int nr, int head0, int vcol) {
  const int nblk = (L + T - 1) / T;

  // The pre block: A and dt_bias of the heads of this core.
  float A[NR_MAX], dt_bias[NR_MAX];
  {
    const float *pre = (const float *)(sl.in_get() + sizeof(int32_t) * AB_OFF);
    for (int j = 0; j < nr; j++) {
      const int h = head0 + j * HEAD_STEP;
      A[j] = pre[h * PRE_STRIDE];
      dt_bias[j] = pre[h * PRE_STRIDE + (ABW_DT - ABW_A)];
    }
    sl.in_put();
  }

#pragma clang loop min_iteration_count(NR_MIN)
  for (int j = 0; j < nr; j++) {
    const int h = head0 + j * HEAD_STEP;
    float *lo, *hi;
    sl.s_get(lo, hi);

    Scale sc;
#pragma clang loop min_iteration_count(1)
    for (int b = 0; b < nblk; b++) {
      const uint8_t *in = sl.in_get();
      const int ntok = L - b * T < T ? L - b * T : T;
      const bf16 *ab = (const bf16 *)(in + sizeof(int32_t) * AB_OFF);
      for (int t = 0; t < LANES; t++) {
        scr[SCR_A + t] = t < ntok ? (float)ab[t * AB_STEP + h] : 0.0f;
        scr[SCR_B + t] = t < ntok ? (float)ab[t * AB_STEP + B_OFF + h] : 0.0f;
      }
      ab_finish(A[j], dt_bias[j], scr);

      bf16 *out = sl.out_get();
      const bf16 *v = (const bf16 *)(in + sizeof(int32_t) * V_OFF) + vcol;
      run_tokens(lo, hi, sc, (const bf16 *)in, v, ntok, out, scr);
      for (int t = ntok; t < T; t++) {
        aie::store_v(out + t * VC, aie::zeros<bf16, LANES>());
        aie::store_v(out + t * VC + LANES, aie::zeros<bf16, LANES>());
      }
      sl.out_put();
      sl.in_put();
    }

    // The state out, times c: the low half, then the high half, one slot at a time.
    for (const float *half : {(const float *)lo, (const float *)hi})
      for (int i = 0; i < S_HALF_WORDS; i += OUT_WORDS) {
        scale_slot((float *)sl.out_get(), half + i, sc.c);
        sl.out_put();
      }
    sl.s_put();
  }
}

} // namespace gdn_prefill

/// pp[0 .. n) = 0. The core calls it one time, before its launch loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// One launch of a core: rtp[RTP_IDX_L] tokens on nr units.
extern "C" void gdn_prefill_core(float *s0lo, float *s0hi, float *s1lo, float *s1hi, uint8_t *in0, uint8_t *in1,
                                 bfloat16 *out0, bfloat16 *out1, float *scr, const int32_t *rtp, int32_t *pp,
                                 int32_t nr, int32_t head0, int32_t vcol, int32_t s_prod, int32_t s_cons,
                                 int32_t in_prod, int32_t in_cons, int32_t out_prod, int32_t out_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const gdn_prefill::Locks lk{(unsigned)s_prod,  (unsigned)s_cons,   (unsigned)in_prod,
                              (unsigned)in_cons, (unsigned)out_prod, (unsigned)out_cons};
  const gdn_prefill::Slots sl{{{s0lo, s0hi}, {s1lo, s1hi}}, {in0, in1}, {out0, out1}, pp, lk};
  gdn_prefill::prefill(sl, scr, rtp[gdn_prefill::RTP_IDX_L], nr, head0, vcol);
}
