//===- gdn_prefill.cc - the gated delta rule over L tokens, one core's units -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call: rtp[L] tokens on nr units, unit j = 4 (m0 + j) + row (nr, m0,
// row constants of the design): v head h = 2 (m0 + j)
// + row / 2, state columns (row % 2) 64 .. + 64 (gdn_prefill_design.h). Per
// unit, its state S[128 k][64 v] fp32 (two 32-column halves in two banks),
// then token blocks of T, per token t (FLM_Xclbin_AIE4 gated_deltanet gdn.cc):
//
//   q, k   = l2norm(q), l2norm(k)  (bf16);  q = bf16(q * bf16(1/sqrt(128)))
//   u      = beta v - (beta decay) (S^T k)
//   S      = decay S + k u^T
//   o      = S^T q
//
// with decay = exp(A softplus(a + dt_bias)), beta = sigmoid(b) from the
// block's a|b on this core. S^T k of token t + 1 is made while token t
// updates S; within a unit S = c S~ (one MAC per element for the update),
// folded back when c gets small and at the end. The state goes back out
// times c through the output slots after the unit's last o block.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "gdn_prefill_design.h"

typedef bfloat16 bf16;
typedef aie::vector<float, 32> v32f;
typedef aie::accum<accfloat, 32> accf32;

// Locks are taken with the fenced (id, value) forms: the pointer forms let
// chess hoist a load of a DMA buffer above its acquire.

static constexpr float L2_EPS = 1e-6f;
// bf16(1 / sqrt(128)), as aie2p rounds it.
static constexpr float Q_SCALE = 0.08837890625f;

// AIE4 has no vector exp / log: 2^t from mul / add, ln(1 + e) as a series
// (decode_block gdn.cc's ab_finish).
/// 2^t for t in [-126, 126] (clamped; rel err ~2e-7).
static inline __attribute__((always_inline)) v32f exp2_c(v32f t) {
  constexpr float kRound = 12582912.0f; // 1.5 * 2^23
  t = aie::min(aie::max(t, -126.0f), 126.0f);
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

/// scr TAB (decay, beta, 1/decay rows) from scr A, B (one lane per token): decay = exp(A softplus(a +
/// dt_bias)), its inverse, beta = sigmoid(b). With e = exp(-|x|):
/// softplus(x) = max(x, 0) + ln(1 + e), ln(1 + e) = 2 atanh(s) for
/// s = e / (2 + e) <= 1/3; sigmoid(x) = 1 / (1 + e), times e if x < 0.
static __attribute__((noinline)) void ab_finish(float A, float dt_bias, float *restrict scr) {
  constexpr float kLog2e = 1.44269504f;
  float *ab_tab = scr + GP_SCR_TAB;
  const v32f x = aie::add(aie::load_v<32>(scr + GP_SCR_A), dt_bias);
  const v32f e = exp2_c(aie::mul(aie::abs(x), -kLog2e).to_vector<float>());
  const v32f half = aie::mul(e, 0.5f).to_vector<float>();
  const v32f s = aie::mul(half, recip_1_2(aie::add(half, 1.0f))).to_vector<float>();
  const v32f s2 = aie::mul(s, s).to_vector<float>();
  accf32 p(aie::broadcast<float, 32>(1.0f / 11));
  for (float c : {1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f})
    p = aie::mac(accf32(aie::broadcast<float, 32>(c)), p.to_vector<float>(), s2);
  const v32f ln1p = aie::mul(aie::mul(p.to_vector<float>(), s).to_vector<float>(), 2.0f).to_vector<float>();
  const v32f softplus = aie::add(aie::max(x, 0.0f), ln1p);
  const v32f t = aie::mul(softplus, A * kLog2e).to_vector<float>();
  aie::store_v(ab_tab, exp2_c(t));
  aie::store_v(ab_tab + 64, exp2_c(aie::neg(t)));

  const v32f b = aie::load_v<32>(scr + GP_SCR_B);
  const v32f eb = exp2_c(aie::mul(aie::abs(b), -kLog2e).to_vector<float>());
  const v32f r = recip_1_2(aie::add(eb, 1.0f));
  aie::store_v(ab_tab + 32, aie::select(r, aie::mul(eb, r).to_vector<float>(), aie::lt(b, 0.0f)));
}

/// 1 / sqrt(sum x^2 + eps) of q and k of every token of a block, ahead of the
/// token loop: a pipelined loop hides the reduce and invsqrt latency.
static void inv_norms(const bf16 *restrict q, const bf16 *restrict k, int step, int ntok, float *restrict iq,
                      float *restrict ik) {
  for (int t = 0; t < ntok; t++)
    chess_prepare_for_pipelining chess_loop_range(1, GP_T) {
      aie::accum<accfloat, 32> sq = aie::zeros<accfloat, 32>();
      aie::accum<accfloat, 32> sk = aie::zeros<accfloat, 32>();
      for (int i = 0; i < GP_DK / 32; i++) {
        sq = aie::mac_square(sq, aie::load_v<32>(q + t * step + i * 32));
        sk = aie::mac_square(sk, aie::load_v<32>(k + t * step + i * 32));
      }
      iq[t] = aie::invsqrt(aie::reduce_add(sq.to_vector<float>()) + L2_EPS);
      ik[t] = aie::invsqrt(aie::reduce_add(sk.to_vector<float>()) + L2_EPS);
    }
}

/// y = bf16(x inv) as fp32.
static inline __attribute__((always_inline)) void normed(const bf16 *restrict x, float inv, float *restrict y) {
  for (int i = 0; i < GP_DK / 32; i++) {
    aie::accum<accfloat, 32> a;
    a.from_vector(aie::load_v<32>(x + i * 32));
    a.from_vector(aie::mul(a.to_vector<float>(), inv).to_vector<bf16>());
    aie::store_v(y + i * 32, a.to_vector<float>());
  }
}

/// normed() of a q, also times bf16(1/sqrt(128)) and rounded again, and of a k.
static inline __attribute__((always_inline)) void normed_qk(const bf16 *restrict q, float iq, const bf16 *restrict k,
                                                            float ik, float *restrict qy, float *restrict ky) {
  for (int i = 0; i < GP_DK / 32; i++) {
    aie::accum<accfloat, 32> a, b;
    a.from_vector(aie::load_v<32>(q + i * 32));
    b.from_vector(aie::load_v<32>(k + i * 32));
    aie::vector<bf16, 32> r = aie::mul(a.to_vector<float>(), iq).to_vector<bf16>();
    a.from_vector(aie::mul(r, bf16(Q_SCALE)).to_vector<bf16>());
    b.from_vector(aie::mul(b.to_vector<float>(), ik).to_vector<bf16>());
    aie::store_v(qy + i * 32, a.to_vector<float>());
    aie::store_v(ky + i * 32, b.to_vector<float>());
  }
}

/// S^T k, both 32-column halves.
static void state_dot_k(const float *restrict lo, const float *restrict hi, const float *restrict k, v32f &sk0,
                        v32f &sk1) {
  accf32 a0 = aie::zeros<accfloat, 32>();
  accf32 a1 = aie::zeros<accfloat, 32>();
  for (int i = 0; i < GP_DK; i++)
    chess_prepare_for_pipelining chess_loop_range(GP_DK, GP_DK) {
      a0 = aie::mac(a0, aie::load_v<32>(lo + i * 32), k[i]);
      a1 = aie::mac(a1, aie::load_v<32>(hi + i * 32), k[i]);
    }
  sk0 = a0.to_vector<float>();
  sk1 = a1.to_vector<float>();
}

/// One token: S = decay S + k u^T, o = S^T q, sk = S^T k_next. Eight MACs a
/// row; separate read and write pointers, or chess will not pipeline it.
static void token_step(float *restrict lo, float *restrict hi, const float *restrict q, const float *restrict k,
                       const float *restrict kn, v32f u0, v32f u1, float decay, v32f &o0, v32f &o1, v32f &sk0,
                       v32f &sk1) {
  accf32 ao0 = aie::zeros<accfloat, 32>(), ao1 = ao0, ak0 = ao0, ak1 = ao0;
  const float *restrict r0 = lo;
  const float *restrict r1 = hi;
  float *restrict w0 = lo;
  float *restrict w1 = hi;
  for (int i = 0; i < GP_DK; i++)
    chess_prepare_for_pipelining chess_loop_range(GP_DK, GP_DK) {
      accf32 n0 = aie::mul(aie::load_v<32>(r0), decay);
      accf32 n1 = aie::mul(aie::load_v<32>(r1), decay);
      r0 += 32;
      r1 += 32;
      const float kk = k[i], qq = q[i], kx = kn[i];
      n0 = aie::mac(n0, u0, kk);
      n1 = aie::mac(n1, u1, kk);
      v32f s0 = n0.to_vector<float>();
      v32f s1 = n1.to_vector<float>();
      aie::store_v(w0, s0);
      aie::store_v(w1, s1);
      w0 += 32;
      w1 += 32;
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

/// The same with the decay held in the scale: S~ += k x^T, six MACs a row at
/// II 6; the halves in different banks (one bank: a load and a store of a
/// row half every 4 cycles at best).
static void token_step_scaled(float *restrict lo, float *restrict hi, const float *restrict q,
                              const float *restrict k, const float *restrict kn, v32f x0, v32f x1, v32f &o0,
                              v32f &o1, v32f &sk0, v32f &sk1) {
  accf32 ao0 = aie::zeros<accfloat, 32>(), ao1 = ao0, ak0 = ao0, ak1 = ao0;
  const float *restrict r0 = lo;
  const float *restrict r1 = hi;
  float *restrict w0 = lo;
  float *restrict w1 = hi;
  for (int i = 0; i < GP_DK; i++)
    chess_prepare_for_pipelining chess_loop_range(GP_DK, GP_DK) {
      accf32 n0, n1;
      n0.from_vector(aie::load_v<32>(r0));
      n1.from_vector(aie::load_v<32>(r1));
      r0 += 32;
      r1 += 32;
      const float kk = k[i], qq = q[i], kx = kn[i];
      n0 = aie::mac(n0, x0, kk);
      n1 = aie::mac(n1, x1, kk);
      v32f s0 = n0.to_vector<float>();
      v32f s1 = n1.to_vector<float>();
      aie::store_v(w0, s0);
      aie::store_v(w1, s1);
      w0 += 32;
      w1 += 32;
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

/// The scale of a unit's state, S = c S~, and 1/c.
struct scale {
  float c = 1.0f, cinv = 1.0f;
};

/// ntok tokens of one block on the unit's state. q, k of token t at
/// qk + t 256 (+ 128), its v at v + t 256, o rows at o + t 64.
static void run_tokens(float *restrict lo, float *restrict hi, scale &sc, bool scaled, const bf16 *q, const bf16 *v,
                       int ntok, bf16 *o, float *scr) {
  constexpr int qk_step = 2 * GP_DK, v_step = 4 * GP_VC;
  const bf16 *k = q + GP_DK;
  float *qf = scr + GP_SCR_Q, *kb = scr + GP_SCR_K, *inv_q = scr + GP_SCR_IQ, *inv_k = scr + GP_SCR_IK;
  const float *ab_tab = scr + GP_SCR_TAB;
  inv_norms(q, k, qk_step, ntok, inv_q, inv_k);

  // S~^T k for the first token; each token then makes the next one's.
  int kp = 0;
  normed(k, inv_k[0], kb);
  v32f sk0, sk1;
  state_dot_k(lo, hi, kb, sk0, sk1);

  for (int t = 0; t < ntok; t++) chess_loop_range(1, GP_T) {
    const float *kf = kb + kp * GP_DK;
    kp ^= 1;
    float *knf = kb + kp * GP_DK;
    // the last token's next k is its own: the S^T k it makes goes unused
    const int tn = t + 1 < ntok ? t + 1 : t;
    normed_qk(q + t * qk_step, inv_q[t], k + tn * qk_step, inv_k[tn], qf, knf);

    // u = beta v - (beta decay) S^T k, with S^T k = c S~^T k
    const float decay = ab_tab[t], beta = ab_tab[32 + t];
    const float bd = beta * decay;
    v32f s0 = aie::mul(sk0, sc.c).to_vector<float>();
    v32f s1 = aie::mul(sk1, sc.c).to_vector<float>();
    accf32 a0, a1;
    a0.from_vector(aie::load_v<32>(v + t * v_step));
    a1.from_vector(aie::load_v<32>(v + t * v_step + 32));
    accf32 u0 = aie::mul(a0.to_vector<float>(), beta);
    accf32 u1 = aie::mul(a1.to_vector<float>(), beta);
    u0 = aie::msc(u0, s0, bd);
    u1 = aie::msc(u1, s1, bd);

    // S = c' S~ + k u^T, c' = c decay: S~ += k (u / c')^T, or fold c' in
    const float c = sc.c * decay;
    v32f o0, o1;
    if (scaled && c >= GP_SCALE_MIN) {
      sc.cinv = sc.cinv * ab_tab[64 + t];
      sc.c = c;
      token_step_scaled(lo, hi, qf, kf, knf, aie::mul(u0.to_vector<float>(), sc.cinv).to_vector<float>(),
                        aie::mul(u1.to_vector<float>(), sc.cinv).to_vector<float>(), o0, o1, sk0, sk1);
      o0 = aie::mul(o0, c).to_vector<float>();
      o1 = aie::mul(o1, c).to_vector<float>();
    } else {
      sc.c = sc.cinv = 1.0f;
      token_step(lo, hi, qf, kf, knf, u0.to_vector<float>(), u1.to_vector<float>(), c, o0, o1, sk0, sk1);
    }
    accf32 c0, c1;
    c0.from_vector(o0);
    c1.from_vector(o1);
    aie::store_v(o + t * GP_VC, c0.to_vector<bf16>());
    aie::store_v(o + t * GP_VC + 32, c1.to_vector<bf16>());
  }
}

extern "C" void gdn_prefill(float *restrict s0lo, float *restrict s0hi, float *restrict s1lo, float *restrict s1hi,
                            const float *restrict pre, uint8 *restrict in0, uint8 *restrict in1,
                            bf16 *restrict out0, bf16 *restrict out1, float *restrict scr,
                            const int32_t *restrict rtp, int32_t nr, int32_t m0, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int L = rtp[GP_RTP_L];
  const int nblk = (L + GP_T - 1) / GP_T;
  int s_par = 0, in_par = 0, out_par = 0;
  acquire_greater_equal(GP_LK_PRE + GP_LOCK_BASE, 1);

  for (int j = 0; j < nr; j++) chess_loop_range(1, GP_NR_COL0) {
    const int h = 2 * (m0 + j) + row / 2;
    const float A = pre[2 * h], dt_bias = pre[2 * h + 1];
    float *lo = s_par ? s1lo : s0lo;
    float *hi = s_par ? s1hi : s0hi;
    s_par ^= 1;
    // the state locks count halves
    acquire_greater_equal(GP_LK_S_CONS + GP_LOCK_BASE, 2);

    scale sc;
    for (int b = 0; b < nblk; b++) chess_loop_range(1, ) {
      const uint8 *in = in_par ? in1 : in0;
      in_par ^= 1;
      acquire_greater_equal(GP_LK_IN_CONS + GP_LOCK_BASE, 1);
      const int ntok = L - b * GP_T < GP_T ? L - b * GP_T : GP_T;
      const bf16 *ab = (const bf16 *)(in + 4 * GP_AB_OFF);
      for (int t = 0; t < 32; t++) {
        scr[GP_SCR_A + t] = t < ntok ? (float)ab[t * 2 * GP_V_HEADS + h] : 0.0f;
        scr[GP_SCR_B + t] = t < ntok ? (float)ab[t * 2 * GP_V_HEADS + GP_V_HEADS + h] : 0.0f;
      }
      ab_finish(A, dt_bias, scr);

      bf16 *out = out_par ? out1 : out0;
      out_par ^= 1;
      acquire_greater_equal(GP_LK_OUT_PROD + GP_LOCK_BASE, 1);
      run_tokens(lo, hi, sc, true, (const bf16 *)in, (const bf16 *)(in + 4 * GP_V_OFF) + row * GP_VC, ntok, out, scr);
      for (int t = ntok; t < GP_T; t++) {
        aie::store_v(out + t * GP_VC, aie::zeros<bf16, 32>());
        aie::store_v(out + t * GP_VC + 32, aie::zeros<bf16, 32>());
      }
      release(GP_LK_OUT_CONS + GP_LOCK_BASE, 1);
      release(GP_LK_IN_PROD + GP_LOCK_BASE, 1);
    }

    // the state out, scaled to S: low half then high, a slot at a time
    for (int i = 0; i < GP_S_SLOTS; i++) {
      const float *src = (i < GP_S_SLOTS / 2 ? lo : hi) + (i % (GP_S_SLOTS / 2)) * GP_OUT_WORDS;
      float *out = (float *)(out_par ? out1 : out0);
      out_par ^= 1;
      acquire_greater_equal(GP_LK_OUT_PROD + GP_LOCK_BASE, 1);
      for (int w = 0; w < GP_OUT_WORDS; w += 32)
        chess_prepare_for_pipelining chess_loop_range(GP_OUT_WORDS / 32, GP_OUT_WORDS / 32) {
          aie::store_v(out + w, aie::mul(aie::load_v<32>(src + w), sc.c).to_vector<float>());
        }
      release(GP_LK_OUT_CONS + GP_LOCK_BASE, 1);
    }
    release(GP_LK_S_PROD + GP_LOCK_BASE, 2);
  }
}
