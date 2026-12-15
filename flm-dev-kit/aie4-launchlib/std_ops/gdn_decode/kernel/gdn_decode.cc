//===- gdn_decode.cc - the middle of a linear layer, one decode token -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch of a core: the v heads h0 + HEAD_STRIDE i, i < nh. Head h
// uses the q, k head h / QK_REP. The design gives nh and h0 as constants.
// Stage 0 (x, ssm_norm, A, dt_bias) comes in on S2MM 1, once a launch. For
// each head, S2MM 0 gives the head input (q|k set, v set + z, ab_w of the
// head), then the S slabs into a ring of SLABS slots:
//   decay and beta of the head from x
//   conv1d + SiLU of the q|k set and of the v set
//   the streaming step (gdn_stream.hpp), S' on the stream
//   y = bf16(rmsnorm(o) ssm_norm silu(z))
//   y, the new conv state of the q|k set, then of the v set, on the stream.
//
// The kernel does the g, s and x locks (iron/gdn_decode_design.py gives
// the lock values as arguments). The numbers come from gdn_decode_params.hpp
// (gdn_decode_design.py --header makes it, read-only).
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
  unsigned g_prod, g_cons, s_prod, s_cons, x_prod, x_cons;
};

/// 2^t for t <= 0, clamped to -126 (rel err ~2e-7). VEXP2.fp32 is faster but gives bf20 only.
inline __attribute__((always_inline)) vf exp2_neg(vf t) {
  t = aie::max(t, -126.0f);
  const vf m = aie::add(t, ROUND_MAGIC);
  const vf f = aie::sub(t, aie::sub(m, ROUND_MAGIC));
  const vf n127 = aie::sub(m, ROUND_MAGIC - 127.0f);
  const vf p2n = aie::vector_cast<float>(aie::to_fixed<int32>(n127, 23));
  accf h(aie::broadcast<float, LANES>(1.5403530e-4f));
#pragma unroll
  for (float c : {1.3333558e-3f, 9.6181291e-3f, 5.5504109e-2f, 0.24022651f, 0.69314718f, 1.0f})
    h = aie::mac(accf(aie::broadcast<float, LANES>(c)), h.to_vector<float>(), f);
  return aie::mul(h.to_vector<float>(), p2n).to_vector<float>();
}

/// 1 / d for d in [1, 2]: a linear guess, then `steps` Newton steps.
inline __attribute__((always_inline)) vf recip_1_2(vf d, int steps) {
  accf a(aie::broadcast<float, LANES>(24.0f / 17.0f));
  vf r = aie::msc(a, d, 8.0f / 17.0f).to_vector<float>();
#pragma unroll
  for (int i = 0; i < steps; i++) {
    accf two(aie::broadcast<float, LANES>(2.0f));
    r = aie::mul(r, aie::msc(two, d, r).to_vector<float>()).to_vector<float>();
  }
  return r;
}

/// -|x| as min(x, -x): one vmin_ge.fp32. aie::abs and a bit_and mask become scalar lane loops in Peano.
inline __attribute__((always_inline)) vf vnabs(vf x) { return aie::min(x, aie::neg(x)); }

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
  const vf e = exp2_neg(aie::mul(vnabs(x), LOG2E).to_vector<float>());
  const vf half = aie::mul(e, 0.5f).to_vector<float>();
  const vf s = aie::mul(half, recip_1_2(aie::add(half, 1.0f), 3)).to_vector<float>();
  const vf s2 = aie::mul(s, s).to_vector<float>();
  accf p(aie::broadcast<float, LANES>(1.0f / 11));
#pragma unroll
  for (float c : {1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f})
    p = aie::mac(accf(aie::broadcast<float, LANES>(c)), p.to_vector<float>(), s2);
  const vf ln1p = aie::mul(aie::mul(p.to_vector<float>(), s).to_vector<float>(), 2.0f).to_vector<float>();
  const vf softplus = aie::add(aie::max(x, 0.0f), ln1p);
  const vf t =
      aie::mul(aie::mul(softplus, aie::load_v<LANES>(ab_in + 2 * LANES)).to_vector<float>(), LOG2E).to_vector<float>();
  aie::store_v(ab_out, exp2_neg(t));

  const vf b = round_bf16(aie::load_v<LANES>(ab_in + LANES));
  const vf eb = exp2_neg(aie::mul(vnabs(b), LOG2E).to_vector<float>());
  const vf r = recip_1_2(aie::add(eb, 1.0f), 3);
  aie::store_v(ab_out + LANES, aie::select(r, aie::mul(eb, r).to_vector<float>(), aie::lt(b, 0.0f)));
}

/// y = silu(sum_t state_t w_t + raw w_last) over CH channels. rows is a
/// channel set: raw, the conv state, w, CH apart. The sum is in fp32; the
/// SiLU uses VEXP2 and a cubic reciprocal step.
template <int CH> __attribute__((noinline)) void conv_silu(bf16 *restrict y, const bf16 *restrict rows) {
  const aie::vector<int32, LANES> magic = aie::broadcast<int32, LANES>(RCP_MAGIC);
  accf one, bias;
  one.from_vector(aie::broadcast<float, LANES>(1.0f));
  bias.from_vector(aie::broadcast<float, LANES>(EXP2_BIAS));
  const bf16 *raw = rows + ROW_RAW * CH, *st = rows + ROW_STATE * CH, *w = rows + ROW_W * CH;
  // 4 chunks a trip: 4 independent chains hide the latency of the long SiLU chain.
  static_assert(CH % (4 * LANES) == 0);
#pragma clang loop min_iteration_count(CH / LANES) unroll_count(4)
  for (int c = 0; c < CH; c += LANES) {
    accf acc = aie::mul(aie::load_v<LANES>(st + c), aie::load_v<LANES>(w + c));
    acc = aie::mac(acc, aie::load_v<LANES>(st + CH + c), aie::load_v<LANES>(w + CH + c));
    acc = aie::mac(acc, aie::load_v<LANES>(st + 2 * CH + c), aie::load_v<LANES>(w + 2 * CH + c));
    acc = aie::mac(acc, aie::load_v<LANES>(raw + c), aie::load_v<LANES>(w + STATE_ROWS * CH + c));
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
#pragma unroll
  for (int i = 0; i < DV; i += LANES) {
    const vf zf = aie::mul(aie::load_v<LANES>(z + i), bf16(1.0f)).to_vector<float>();
    const vf naz = vnabs(zf);
    vf t = aie::mul(naz, LOG2E).to_vector<float>();
    t = aie::max(t, -126.0f);
    const vf m = aie::add(t, ROUND_MAGIC);
    const vf f = aie::sub(t, aie::sub(m, ROUND_MAGIC));
    const vf k127 = aie::sub(m, ROUND_MAGIC - 127.0f);
    const vf p2k = aie::vector_cast<float>(aie::to_fixed<int32>(k127, 23));
    accf h(aie::broadcast<float, LANES>(0.0096181291f));
#pragma unroll
    for (float c : {0.0555041087f, 0.2402265070f, 0.6931471806f, 1.0f})
      h = aie::mac(accf(aie::broadcast<float, LANES>(c)), h.to_vector<float>(), f);
    const vf ev = aie::mul(h.to_vector<float>(), p2k).to_vector<float>();
    const vf r = recip_1_2(aie::add(ev, 1.0f), 2);
    const vf er = aie::mul(ev, r).to_vector<float>();
    accf a(aie::max(zf, 0.0f));
    const vf g = aie::mac(a, naz, er).to_vector<float>();
    const vf p = aie::mul(aie::load_v<LANES>(o + i), aie::load_v<LANES>(w + i)).to_vector<float>();
    const vf q = aie::mul(p, s).to_vector<float>();
    aie::store_v(y + i, aie::mul(q, g).to_vector<bf16>());
  }
}

/// n stream words (64 bytes each) from src.
__attribute__((noinline)) void put_words(const bf16 *restrict src, int n) {
  // Post-increment pointer: an index form costs a shift and a dj move per word (4 cycles a word).
#pragma clang loop min_iteration_count(2)
  for (int j = 0; j < n; ++j) {
    const vo v = aie::load_v<LANES>(src);
    src += LANES;
    put_ms(v16int32(v.cast_to<int32_t>()), false);
  }
}

/// The last stream word of a launch, with TLAST. Without it the switch ports from the core to the mem tile stay
/// inside a frame, and the next program's first packet on them keeps its header (AIE4 spec 3.4.2.3.1, p.97).
__attribute__((noinline)) void put_last_word(const bf16 *restrict src) {
  const vo v = aie::load_v<LANES>(src);
  put_ms(v16int32(v.cast_to<int32_t>()), true);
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
  alignas(128) float io[3 * LANES]; // u in, w | z out of the asm
  const float *SA = ring.take();
  WZ wz = phase_a(SA, KF, QF);
  for (int s = 0; s < HEAD_SLABS - 1; ++s) {
    const float *SB = SA;
    const UO r = u_and_o(wz, vh, s, hd);
    aie::store_v(o_out + s * LANES, r.o);
    aie::store_v(io, r.u);
    SA = ring.take();
    gdn_ab_put(SB, SA, KF, QF, io, io + LANES, hd.a);
    wz = {aie::load_v<LANES>(io + LANES), aie::load_v<LANES>(io + 2 * LANES)};
    ring.give(SB);
  }
  const UO r = u_and_o(wz, vh, HEAD_SLABS - 1, hd);
  aie::store_v(o_out + (HEAD_SLABS - 1) * LANES, r.o);
  aie::store_v(io, r.u);
  gdn_b_put(SA, KF, io, hd.a);
  ring.give(SA);
}

/// One launch: the nh v heads h0 + HEAD_STRIDE i of this core.
void decode(const bf16 *restrict xn, const bf16 *restrict gin, const float *restrict ring_base,
            float *restrict scr, int nh, int h0, const Locks &lk) {
  float *ab_in = scr + SCR_AB, *ab_out = scr + SCR_DB;
  bf16 *o = (bf16 *)(scr + SCR_O), *qkc = (bf16 *)(scr + SCR_QK), *vc = (bf16 *)(scr + SCR_V);
  bf16 *y = (bf16 *)(scr + SCR_Y);
  const bf16 *x = xn, *norm = xn + 2 * XN_NORM;
  const float *A = (const float *)xn + XN_A, *dt = (const float *)xn + XN_DT;
  const bf16 *qr = gin, *vr = gin + 2 * GIN_V, *abw = gin + 2 * GIN_AB;
  acquire_greater_equal(xn, lk.x_cons, 1);

  Ring ring{ring_base, lk, 0};
  for (int i = 0; i < nh; ++i) {
    const int h = h0 + HEAD_STRIDE * i;
    acquire_greater_equal(gin, lk.g_cons, 1);
    // a | b = x [W_alpha | W_beta] of the v head, fp32 sums (lane 0)
#pragma unroll
    for (int j = 0; j < 4 * LANES; j += LANES)
      aie::store_v(ab_in + j, aie::zeros<float, LANES>());
    // Own post-increment pointers and 2 accumulators each: the 2 load slots bound the loop (3 a step).
    const bf16 *px = x, *pa = abw, *pb = abw + D;
    accf a0 = aie::zeros<accfloat, LANES>(), a1 = a0, b0 = a0, b1 = a0;
#pragma clang loop min_iteration_count(D / (2 * LANES))
    for (int k = 0; k < D; k += 2 * LANES) {
      const vo x0 = aie::load_v<LANES>(px), x1 = aie::load_v<LANES>(px + LANES);
      a0 = aie::mac(a0, x0, aie::load_v<LANES>(pa));
      b0 = aie::mac(b0, x0, aie::load_v<LANES>(pb));
      a1 = aie::mac(a1, x1, aie::load_v<LANES>(pa + LANES));
      b1 = aie::mac(b1, x1, aie::load_v<LANES>(pb + LANES));
      px += 2 * LANES;
      pa += 2 * LANES;
      pb += 2 * LANES;
    }
    ab_in[0] = aie::reduce_add(aie::add(a0.to_vector<float>(), a1.to_vector<float>()));
    ab_in[LANES] = aie::reduce_add(aie::add(b0.to_vector<float>(), b1.to_vector<float>()));
    ab_in[2 * LANES] = A[h];
    ab_in[3 * LANES] = dt[h];
    ab_finish(ab_in, ab_out);
    conv_silu<QK_CH>(qkc, qr);
    conv_silu<V_CH>(vc, vr);
    alignas(128) float KF[DK], QF[DK];
    Head hd;
    hd.kq = head_setup(qkc, qkc + DK, KF, QF);
    hd.a = ab_out[0];
    hd.b = ab_out[LANES];
    hd.ab = hd.a * hd.b;
    head_step(ring, hd, vc, KF, QF, o);
    gated_norm(y, o, vr + ROW_Z * V_CH, norm);
    put_words(y, DV / LANES);
    // The new conv state is the last STATE_ROWS rows of [state; raw]: the
    // state rows 1.., then raw. First the q|k set, then the v set.
    put_words(qr + (ROW_STATE + 1) * QK_CH, (STATE_ROWS - 1) * QK_CH / LANES);
    put_words(qr + ROW_RAW * QK_CH, QK_CH / LANES);
    put_words(vr + (ROW_STATE + 1) * V_CH, (STATE_ROWS - 1) * V_CH / LANES);
    const bf16 *rr = vr + ROW_RAW * V_CH;
    if (i < nh - 1) {
      put_words(rr, V_CH / LANES);
    } else { // the end of the stream of this launch
      put_words(rr, V_CH / LANES - 1);
      put_last_word(rr + V_CH - LANES);
    }
    release(const_cast<bf16 *>(gin), lk.g_prod, 1);
  }
  release(const_cast<bf16 *>(xn), lk.x_prod, 1);
}

} // namespace gdn_decode

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One launch of a core.
extern "C" void gdn_decode_core(const bfloat16 *xn, const bfloat16 *gin, const float *ring, float *scr,
                                     int32_t nh, int32_t h0, int32_t g_prod, int32_t g_cons, int32_t s_prod,
                                     int32_t s_cons, int32_t x_prod, int32_t x_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const gdn_decode::Locks lk{(unsigned)g_prod, (unsigned)g_cons, (unsigned)s_prod,
                                  (unsigned)s_cons, (unsigned)x_prod, (unsigned)x_cons};
  trace_sync0(); // trace sync points (make trace): the start and the end of the launch
  gdn_decode::decode(xn, gin, ring, scr, nh, h0, lk);
  trace_sync1();
}
