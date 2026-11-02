//===- gdn_decode.cc - the middle of a linear layer, one decode token -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch of a core: the v heads h0 + CORES i, i < nh. The
// design gives nh and h0 as constants. First the kernel finds the decay and
// beta of each head from x. Then, for each head:
//   conv1d + SiLU of the q, k, v channels of the head
//   the streaming step (gdn_stream.hpp) on q, k: l2-normed and rounded to
//   bf16 (q also times Q_SCALE).
//     The S slabs come in on S2MM 0 into a ring of SLABS slots. S' goes out
//     on the core stream:
//     A(0) ; [B(0)|A(1)] ; [B(1)|A(2)] ; [B(2)|A(3)] ; B(3)
//   y = bf16(rmsnorm(o) ssm_norm silu(z))
//   y, then the share of the new conv state of this core, on the stream.
//
// The kernel does the w, s and in locks (iron/gdn_decode_design.py gives the
// lock values as arguments). The BD chain of the slabs has the slabs of one
// launch, thus the ring slot starts at 0 in each call. The numbers come from
// gdn_decode_params.hpp, which gdn_decode_design.py --header makes (read-only).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "gdn_decode_params.hpp"
#include "gdn_stream.hpp"

namespace gdn_decode {

using bf16 = bfloat16;

// 1 / d for d >= 1: a bit-trick seed and one cubic step. VEXP2 takes its
// input biased by EXP2_BIAS.
constexpr int32_t RCP_MAGIC = 0x7EF311C7;
constexpr float EXP2_BIAS = 895.001f;
constexpr float EXP2_CLAMP = 64.0f;
constexpr float LOG2E = 1.44269504f;
constexpr float ROUND_MAGIC = 12582912.0f; // 1.5 * 2^23

/// The locks of the kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned w_prod, w_cons, s_prod, s_cons, in_prod, in_cons;
};

/// 2^t for t <= 0, clamped to -126 (rel err ~2e-7). AIE4 has no vector exp.
inline __attribute__((always_inline)) vf exp2_neg(vf t) {
  t = aie::max(t, -126.0f);
  const vf m = aie::add(t, ROUND_MAGIC);
  const vf f = aie::sub(t, aie::sub(m, ROUND_MAGIC));
  const vf n127 = aie::sub(m, ROUND_MAGIC - 127.0f);
  const vf p2n = aie::vector_cast<float>(aie::to_fixed<int32>(n127, 23));
  accf h(aie::broadcast<float, LANES>(1.5403530e-4f));
  for (float c : {1.3333558e-3f, 9.6181291e-3f, 5.5504109e-2f, 0.24022651f, 0.69314718f, 1.0f})
    h = aie::mac(accf(aie::broadcast<float, LANES>(c)), h.to_vector<float>(), f);
  return aie::mul(h.to_vector<float>(), p2n).to_vector<float>();
}

/// 1 / d for d in [1, 2]: a linear guess, then `steps` Newton steps.
inline __attribute__((always_inline)) vf recip_1_2(vf d, int steps) {
  accf a(aie::broadcast<float, LANES>(24.0f / 17.0f));
  vf r = aie::msc(a, d, 8.0f / 17.0f).to_vector<float>();
  for (int i = 0; i < steps; i++) {
    accf two(aie::broadcast<float, LANES>(2.0f));
    r = aie::mul(r, aie::msc(two, d, r).to_vector<float>()).to_vector<float>();
  }
  return r;
}

inline __attribute__((always_inline)) vf round_bf16(vf x) {
  accf a;
  a.from_vector(x);
  a.from_vector(a.to_vector<bf16>());
  return a.to_vector<float>();
}

/// decay = exp(A softplus(bf16(a) + dt_bias)), beta = sigmoid(bf16(b)).
/// With e = exp(-|x|): softplus(x) = max(x, 0) + ln(1 + e), and
/// ln(1 + e) = 2 atanh(s) for s = e / (2 + e) <= 1/3. sigmoid(x) = 1 / (1 + e),
/// times e if x < 0.
/// ab_in: [a | b | A | dt_bias][LANES heads] -> ab_out: [decay | beta][LANES].
__attribute__((noinline)) void ab_finish(const float *restrict ab_in, float *restrict ab_out) {
  const vf x = aie::add(round_bf16(aie::load_v<LANES>(ab_in)), aie::load_v<LANES>(ab_in + 3 * LANES));
  const vf e = exp2_neg(aie::mul(aie::abs(x), -LOG2E).to_vector<float>());
  const vf half = aie::mul(e, 0.5f).to_vector<float>();
  const vf s = aie::mul(half, recip_1_2(aie::add(half, 1.0f), 3)).to_vector<float>();
  const vf s2 = aie::mul(s, s).to_vector<float>();
  accf p(aie::broadcast<float, LANES>(1.0f / 11));
  for (float c : {1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f})
    p = aie::mac(accf(aie::broadcast<float, LANES>(c)), p.to_vector<float>(), s2);
  const vf ln1p = aie::mul(aie::mul(p.to_vector<float>(), s).to_vector<float>(), 2.0f).to_vector<float>();
  const vf softplus = aie::add(aie::max(x, 0.0f), ln1p);
  const vf t =
      aie::mul(aie::mul(softplus, aie::load_v<LANES>(ab_in + 2 * LANES)).to_vector<float>(), LOG2E).to_vector<float>();
  aie::store_v(ab_out, exp2_neg(t));

  const vf b = round_bf16(aie::load_v<LANES>(ab_in + LANES));
  const vf eb = exp2_neg(aie::mul(aie::abs(b), -LOG2E).to_vector<float>());
  const vf r = recip_1_2(aie::add(eb, 1.0f), 3);
  aie::store_v(ab_out + LANES, aie::select(r, aie::mul(eb, r).to_vector<float>(), aie::lt(b, 0.0f)));
}

/// y = silu(sum_t state_t w_t + raw w_last) over ROW_CH channels. rows is a
/// channel set: raw, the conv state, w, ROW_CH apart. The sum is in fp32; the
/// SiLU uses VEXP2 and a cubic reciprocal step.
__attribute__((noinline)) void conv_silu(bf16 *restrict y, const bf16 *restrict rows) {
  const aie::vector<int32, LANES> magic = aie::broadcast<int32, LANES>(RCP_MAGIC);
  accf one, bias;
  one.from_vector(aie::broadcast<float, LANES>(1.0f));
  bias.from_vector(aie::broadcast<float, LANES>(EXP2_BIAS));
  const bf16 *raw = rows + ROW_RAW * ROW_CH, *st = rows + ROW_STATE * ROW_CH, *w = rows + ROW_W * ROW_CH;
#pragma clang loop min_iteration_count(ROW_CH / LANES)
  for (int c = 0; c < ROW_CH; c += LANES) {
    accf acc = aie::mul(aie::load_v<LANES>(st + c), aie::load_v<LANES>(w + c));
    acc = aie::mac(acc, aie::load_v<LANES>(st + ROW_CH + c), aie::load_v<LANES>(w + ROW_CH + c));
    acc = aie::mac(acc, aie::load_v<LANES>(st + 2 * ROW_CH + c), aie::load_v<LANES>(w + 2 * ROW_CH + c));
    acc = aie::mac(acc, aie::load_v<LANES>(raw + c), aie::load_v<LANES>(w + STATE_ROWS * ROW_CH + c));
    const vf v = acc.to_vector<float>();
    vf t = aie::mac(bias, v, -LOG2E).to_vector<float>();
    t = aie::max(aie::min(t, EXP2_BIAS + EXP2_CLAMP), EXP2_BIAS - EXP2_CLAMP);
    accf e(::exp2_bf20_hw((v32accfloat)accf(t)));
    const vf d = aie::add(e, one).to_vector<float>();
    vf r = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
    e = aie::msc(one, d, r);
    const vf eps = e.to_vector<float>();
    e = aie::mac(e, eps, eps);
    accf ra;
    ra.from_vector(r);
    r = aie::mac(ra, r, e.to_vector<float>()).to_vector<float>();
    aie::store_v(y + c, aie::mul(v, r).to_vector<bf16>());
  }
}

/// y = bf16(((o w) s) silu(z)), s = 1 / rms(o) over DV.
/// silu(z) = relu(z) - |z| e / (1 + e), e = exp(-|z|).
__attribute__((noinline)) void gated_norm(bf16 *restrict y, const bf16 *restrict o, const bf16 *restrict z,
                                          const bf16 *restrict w) {
  accf sa = aie::zeros<accfloat, LANES>();
#pragma unroll
  for (int i = 0; i < DV; i += LANES) {
    const vo v = aie::load_v<LANES>(o + i);
    sa = aie::mac(sa, v, v);
  }
  const float s = aie::invsqrt(aie::reduce_add(sa.to_vector<float>()) * (1.0f / DV) + RN_EPS);
#pragma clang loop min_iteration_count(DV / LANES)
  for (int i = 0; i < DV; i += LANES) {
    const vf zf = aie::mul(aie::load_v<LANES>(z + i), bf16(1.0f)).to_vector<float>();
    vf t = aie::mul(aie::abs(zf), -LOG2E).to_vector<float>();
    t = aie::max(t, -126.0f);
    const vf m = aie::add(t, ROUND_MAGIC);
    const vf f = aie::sub(t, aie::sub(m, ROUND_MAGIC));
    const vf k127 = aie::sub(m, ROUND_MAGIC - 127.0f);
    const vf p2k = aie::vector_cast<float>(aie::to_fixed<int32>(k127, 23));
    accf h(aie::broadcast<float, LANES>(0.0096181291f));
    for (float c : {0.0555041087f, 0.2402265070f, 0.6931471806f, 1.0f})
      h = aie::mac(accf(aie::broadcast<float, LANES>(c)), h.to_vector<float>(), f);
    const vf ev = aie::mul(h.to_vector<float>(), p2k).to_vector<float>();
    const vf r = recip_1_2(aie::add(ev, 1.0f), 2);
    const vf er = aie::mul(ev, r).to_vector<float>();
    accf a(aie::max(zf, 0.0f));
    const vf g = aie::msc(a, aie::abs(zf), er).to_vector<float>();
    const vf p = aie::mul(aie::load_v<LANES>(o + i), aie::load_v<LANES>(w + i)).to_vector<float>();
    const vf q = aie::mul(p, s).to_vector<float>();
    aie::store_v(y + i, aie::mul(q, g).to_vector<bf16>());
  }
}

/// n stream words (64 bytes each) from src.
__attribute__((noinline)) void put_words(const bf16 *restrict src, int n) {
#pragma clang loop min_iteration_count(2)
  for (int j = 0; j < n; ++j) {
    const vo v = aie::load_v<LANES>(src + j * LANES);
    put_ms(v16int32(v.cast_to<int32_t>()), false);
  }
}

/// KF, QF: the normed k and q of the head as fp32. Returns k . q.
inline __attribute__((always_inline)) float head_setup(const bf16 *restrict q, const bf16 *restrict k,
                                                       float *restrict KF, float *restrict QF) {
  accf sq = aie::zeros<accfloat, LANES>(), sk = sq;
#pragma unroll
  for (int i = 0; i < DK / LANES; ++i) {
    sq = aie::mac_square(sq, aie::load_v<LANES>(q + i * LANES));
    sk = aie::mac_square(sk, aie::load_v<LANES>(k + i * LANES));
  }
  const float iq = aie::invsqrt(aie::reduce_add(sq.to_vector<float>()) + L2_EPS);
  const float ik = aie::invsqrt(aie::reduce_add(sk.to_vector<float>()) + L2_EPS);
  accf d = aie::zeros<accfloat, LANES>();
#pragma unroll
  for (int i = 0; i < DK / LANES; ++i) {
    accf qa, ka;
    qa.from_vector(aie::load_v<LANES>(q + i * LANES));
    ka.from_vector(aie::load_v<LANES>(k + i * LANES));
    const vo qr = aie::mul(qa.to_vector<float>(), iq).to_vector<bf16>();
    qa.from_vector(aie::mul(qr, bf16(Q_SCALE)).to_vector<bf16>());
    ka.from_vector(aie::mul(ka.to_vector<float>(), ik).to_vector<bf16>());
    const vf qn = qa.to_vector<float>(), kn = ka.to_vector<float>();
    aie::store_v(QF + i * LANES, qn);
    aie::store_v(KF + i * LANES, kn);
    d = aie::mac(d, kn, qn);
  }
  return aie::reduce_add(d.to_vector<float>());
}

/// The state slab ring of a core.
struct Ring {
  const float *base;
  const Locks &lk;
  int slot; // the slot of the next slab

  /// The next slab, when the DMA has filled it.
  const float *take() {
    const float *S = base + slot * SLAB_WORDS;
    acquire_greater_equal(S, lk.s_cons, 1);
    slot = slot == SLABS - 1 ? 0 : slot + 1;
    return S;
  }

  /// Give back the oldest slab to the DMA.
  void give(const float *S) const { release(const_cast<float *>(S), lk.s_prod, 1); }
};

/// The streaming step of one head: S' on the stream, o to o_out.
void head_step(Ring &ring, const Head &hd, const bf16 *restrict vh, const float *restrict KF,
               const float *restrict QF, bf16 *restrict o_out) {
  const float *SA = ring.take();
  WZ wz = phase_a(SA, KF, QF);
  for (int s = 0; s < HEAD_SLABS - 1; ++s) {
    const float *SB = SA;
    const UO r = u_and_o(wz, vh, s, hd);
    aie::store_v(o_out + s * LANES, r.o);
    SA = ring.take();
    wz = phase_ab_put(SB, SA, KF, QF, hd.a, r.u);
    ring.give(SB);
  }
  const UO r = u_and_o(wz, vh, HEAD_SLABS - 1, hd);
  aie::store_v(o_out + (HEAD_SLABS - 1) * LANES, r.o);
  phase_b_put(SA, KF, hd.a, r.u);
  ring.give(SA);
}

/// One launch: the nh heads h0 + CORES i of this core.
void decode(const bf16 *restrict in, const bf16 *restrict w, const float *restrict ring_base, float *restrict scr,
            int nh, int h0, const Locks &lk) {
  float *ab_in = scr + SCR_AB, *ab_out = scr + SCR_DB;
  bf16 *o = (bf16 *)(scr + SCR_O), *qkc = (bf16 *)(scr + SCR_QK), *vc = (bf16 *)(scr + SCR_V);
  bf16 *y = (bf16 *)(scr + SCR_Y);
  const bf16 *x = in, *norm = in + 2 * X_WORDS;
  const bf16 *qk_rows = in + 2 * IN_QK, *v_rows = qk_rows + nh * QK_ROWS * ROW_CH;
  // The v of a pair is 2 DV channels. Head h0 + CORES i of an odd core is the
  // second of its pair: its v is the upper DV channels.
  const int odd = h0 & 1;
  acquire_greater_equal(w, lk.w_cons, 1);
  acquire_greater_equal(in, lk.in_cons, 1);

  // a | b = x [W_alpha | W_beta] of each head, fp32 sums
  for (int i = 0; i < 4 * LANES; i += LANES)
    aie::store_v(ab_in + i, aie::zeros<float, LANES>());
  for (int i = 0; i < nh; i++) {
    const bf16 *wa = w + i * 2 * ABW_WORDS, *wb = wa + D;
    accf a = aie::zeros<accfloat, LANES>(), b = a;
#pragma clang loop min_iteration_count(D / LANES)
    for (int k = 0; k < D; k += LANES) {
      const vo xv = aie::load_v<LANES>(x + k);
      a = aie::mac(a, xv, aie::load_v<LANES>(wa + k));
      b = aie::mac(b, xv, aie::load_v<LANES>(wb + k));
    }
    ab_in[i] = aie::reduce_add(a.to_vector<float>());
    ab_in[LANES + i] = aie::reduce_add(b.to_vector<float>());
    ab_in[2 * LANES + i] = ((const float *)wa)[ABW_A];
    ab_in[3 * LANES + i] = ((const float *)wa)[ABW_DT];
  }
  ab_finish(ab_in, ab_out);
  release(const_cast<bf16 *>(w), lk.w_prod, 1);

  Ring ring{ring_base, lk, 0};
  for (int i = 0; i < nh; ++i) {
    const bf16 *qr = qk_rows + i * QK_ROWS * ROW_CH, *vr = v_rows + i * V_ROWS * ROW_CH;
    conv_silu(qkc, qr);
    conv_silu(vc, vr);
    alignas(128) float KF[DK], QF[DK];
    Head hd;
    hd.kq = head_setup(qkc, qkc + DK, KF, QF);
    hd.a = ab_out[i];
    hd.b = ab_out[LANES + i];
    hd.ab = hd.a * hd.b;
    head_step(ring, hd, vc + odd * DV, KF, QF, o);

    gated_norm(y, o, vr + ROW_Z * ROW_CH + odd * DV, norm);
    put_words(y, DV / LANES);
    // The new conv state is the last STATE_ROWS rows of [state; raw]: the
    // state rows 1.., then raw. An even core sends the q|k of the pair, an
    // odd core the v.
    const bf16 *sr = odd ? vr : qr;
    put_words(sr + (ROW_STATE + 1) * ROW_CH, (STATE_ROWS - 1) * ROW_CH / LANES);
    put_words(sr + ROW_RAW * ROW_CH, ROW_CH / LANES);
  }
  release(const_cast<bf16 *>(in), lk.in_prod, 1);
}

} // namespace gdn_decode

/// One launch of a core.
extern "C" void gdn_decode_core(const bfloat16 *in, const bfloat16 *w, const float *ring, float *scr, int32_t nh,
                                int32_t h0, int32_t w_prod, int32_t w_cons, int32_t s_prod, int32_t s_cons,
                                int32_t in_prod, int32_t in_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const gdn_decode::Locks lk{(unsigned)w_prod, (unsigned)w_cons, (unsigned)s_prod,
                             (unsigned)s_cons, (unsigned)in_prod, (unsigned)in_cons};
  gdn_decode::decode(in, w, ring, scr, nh, h0, lk);
}
