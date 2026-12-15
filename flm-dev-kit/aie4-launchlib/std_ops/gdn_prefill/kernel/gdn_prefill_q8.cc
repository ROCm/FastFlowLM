//===- gdn_prefill_q8.cc - Q8_1 gated delta rule in chunks of CHUNK tokens -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Q8_1 qkv input -> bf16 chunk math (reuses 8 hand-scheduled asm leaves from kernel/asm/) ->
// Q8_1 o output via 4-core peer ring (0->1->2->3->0 on CT_MM2S_PEER->SS0) + fp32 state S on MS0.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "gdn_prefill_q8_params.hpp"

namespace gdn_prefill_q8 {

using bf16 = bfloat16;
using vf = aie::vector<float, LANES>;
using vh = aie::vector<bf16, LANES>;
using accf = aie::accum<accfloat, LANES>;

static_assert(CHUNK == LANES && CHUNK == 2 * T && VC == 2 * LANES && KB * LANES == DK && KB % 2 == 0);
static_assert(ROWS == 2 * LANES && OUT_WORDS == 576 && PEER_SLICE_WORDS == 144);

constexpr int BF16_PER_WORD = 2;
constexpr int TQ_STEP = 2 * DK;
constexpr int AB_STEP = BF16_PER_WORD * AB_WORDS / T;
constexpr int B_OFF = V_HEADS;
constexpr int ROW = 2 * LANES;
constexpr float LOG2E = 1.44269504f;
constexpr int SUB_MIN = 4;
constexpr int32_t RSQRT_MAGIC = 0x5f375a86;

// Reused hand-scheduled asm leaves (from kernel/asm/)
extern "C" void gdn_ingest_norm_asm(const bf16 *q, const bf16 *k, const float *siq, const float *sik, bf16 *kr,
                                    bf16 *qr, int nn, int qk_tail_bytes);
extern "C" void gdn_mmac_rows_asm(const bf16 *vec, const bf16 *m, float *out);
extern "C" void gdn_transpose_asm(const bf16 *a, const bf16 *b, int s, const bf16 *onehot, int n, bf16 *d);
extern "C" void gdn_pieces_asm(const float *sl, const float *sh, bf16 *d, int n);
extern "C" void gdn_coef_asm(float *g, const bf16 *onehot, const float *scr, int n);
extern "C" void gdn_yo_asm(float *xp, const bf16 *vb, const float *scr, int n);
extern "C" void gdn_sub_asm(float *xp, const float *g, int n);
extern "C" void gdn_upd1_asm(float *lo, float *hi, const bf16 *kt, const bf16 *gm, float gl);

inline __attribute__((always_inline)) vf to_f(vh x) {
  accf a;
  a.from_vector(x);
  return a.to_vector<float>();
}
inline __attribute__((always_inline)) vh to_h(vf x) {
  accf a;
  a.from_vector(x);
  return a.to_vector<bf16>();
}

inline __attribute__((always_inline)) vf exp2_c(vf t) {
  constexpr float ROUND = 12582912.0f;
  t = aie::min(aie::max(t, -126.0f), 126.0f);
  const vf m = aie::add(t, ROUND);
  const vf f = aie::sub(t, aie::sub(m, ROUND));
  const vf n127 = aie::sub(m, ROUND - 127.0f);
  const vf p2n = aie::vector_cast<float>(aie::to_fixed<int32>(n127, 23));
  accf h(aie::broadcast<float, LANES>(1.5403530e-4f));
  constexpr float ec[6] = {1.3333558e-3f, 9.6181291e-3f, 5.5504109e-2f, 0.24022651f, 0.69314718f, 1.0f};
#pragma unroll
  for (int i = 0; i < 6; i++)
    h = aie::mac(accf(aie::broadcast<float, LANES>(ec[i])), h.to_vector<float>(), f);
  return aie::mul(h.to_vector<float>(), p2n).to_vector<float>();
}

inline __attribute__((always_inline)) vf recip_1_2(vf d) {
  accf a(aie::broadcast<float, LANES>(24.0f / 17.0f));
  vf r = aie::msc(a, d, 8.0f / 17.0f).to_vector<float>();
#pragma unroll
  for (int i = 0; i < 3; i++) {
    accf two(aie::broadcast<float, LANES>(2.0f));
    r = aie::mul(r, aie::msc(two, d, r).to_vector<float>()).to_vector<float>();
  }
  return r;
}

static __attribute__((noinline)) void gates(float A, float dt_bias, int n, float *restrict scr) {
  const vf x = aie::add(aie::load_v<LANES>(scr + SCR_A), dt_bias);
  const vf e = exp2_c(aie::mul(aie::min(x, aie::neg(x)), LOG2E).to_vector<float>());
  const vf half = aie::mul(e, 0.5f).to_vector<float>();
  const vf s = aie::mul(half, recip_1_2(aie::add(half, 1.0f))).to_vector<float>();
  const vf s2 = aie::mul(s, s).to_vector<float>();
  accf p(aie::broadcast<float, LANES>(1.0f / 11));
  constexpr float lc[5] = {1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f};
#pragma unroll
  for (int i = 0; i < 5; i++)
    p = aie::mac(accf(aie::broadcast<float, LANES>(lc[i])), p.to_vector<float>(), s2);
  const vf ln1p = aie::mul(aie::mul(p.to_vector<float>(), s).to_vector<float>(), 2.0f).to_vector<float>();
  const vf softplus = aie::add(aie::max(x, 0.0f), ln1p);
  const aie::mask<LANES> valid = aie::mask<LANES>::from_uint32(n >= LANES ? ~0u : (1u << n) - 1);
  const vf one = aie::broadcast<float, LANES>(1.0f);
  vf gp = aie::select(one, exp2_c(aie::mul(softplus, A * LOG2E).to_vector<float>()), valid);
  aie::store_v(scr + SCR_DECAY, gp);

  const vf b = aie::load_v<LANES>(scr + SCR_B);
  const vf eb = exp2_c(aie::mul(aie::min(b, aie::neg(b)), LOG2E).to_vector<float>());
  const vf r = recip_1_2(aie::add(eb, 1.0f));
  const vf bt = aie::select(r, aie::mul(eb, r).to_vector<float>(), aie::lt(b, 0.0f));
  const vf beta_v = aie::select(aie::zeros<float, LANES>(), bt, valid);
  aie::store_v(scr + SCR_BETA, beta_v);
  vf rs = aie::shuffle_down_fill(gp, one, 1);
#pragma unroll
  for (unsigned st = 1; st < CHUNK; st *= 2) {
    gp = aie::mul(gp, aie::shuffle_up_fill(gp, one, st)).to_vector<float>();
    rs = aie::mul(rs, aie::shuffle_down_fill(rs, one, st)).to_vector<float>();
  }
  aie::store_v(scr + SCR_G, gp);
  aie::store_v(scr + SCR_BG, aie::mul(beta_v, gp).to_vector<float>());
  aie::store_v(scr + SCR_R, rs);
}

static __attribute__((noinline)) void inv_norms(const bf16 *restrict q, const bf16 *restrict k, int ntok,
                                                float *restrict iq) {
  float *ik = iq + T;
  const int nn = ntok < SUB_MIN ? SUB_MIN : ntok;
#pragma clang loop min_iteration_count(SUB_MIN)
  for (int t = 0; t < nn; t++) {
    accf sq = aie::mul_square(aie::load_v<LANES>(q));
    accf sk = aie::mul_square(aie::load_v<LANES>(k));
#pragma unroll
    for (int i = 1; i < KB; i++) {
      sq = aie::mac_square(sq, aie::load_v<LANES>(q + i * LANES));
      sk = aie::mac_square(sk, aie::load_v<LANES>(k + i * LANES));
    }
    *iq++ = aie::reduce_add(sq.to_vector<float>());
    *ik++ = aie::reduce_add(sk.to_vector<float>());
    q += TQ_STEP, k += TQ_STEP;
  }
  iq -= nn;
  const vf x = aie::add(aie::load_v<LANES>(iq), L2_EPS);
  const vf h = aie::mul(x, 0.5f).to_vector<float>();
  vf y = aie::sub(aie::broadcast<int32, LANES>(RSQRT_MAGIC), aie::downshift(x.cast_to<int32>(), 1)).cast_to<float>();
#pragma clang loop unroll(disable)
  for (int s = 0; s < 3; s++) {
    accf c(aie::broadcast<float, LANES>(1.5f));
    y = aie::mul(y, aie::msc(c, h, aie::mul(y, y).to_vector<float>()).to_vector<float>()).to_vector<float>();
  }
  aie::store_v(iq, y);
}

// Dequantize nn Q8_1 rows (sub-blocks sb0..sb0+n_sub-1) with byte stride src_step into dst with bf16 stride dst_step.
static __attribute__((noinline)) void deq_rows_q8(const uint8_t *restrict src, int src_step, int sb0, int n_sub,
                                                  bf16 *restrict dst, int dst_step, int nn) {
#pragma clang loop unroll(disable)
  for (int t = 0; t < nn; ++t) {
    const uint8_t *b = src + t * src_step;
    const aie::vector<bf16, 8> dv = aie::load_v<8>(reinterpret_cast<const bf16 *>(b + 256));
#pragma clang loop unroll(disable)
    for (int s = 0; s < n_sub; ++s) {
      const int j = sb0 + s;
      const vf qf = aie::to_float<float>(aie::load_v<32>(reinterpret_cast<const int8_t *>(b + j * 32)), 0);
      aie::store_v(dst + s * 32, aie::mul(qf, static_cast<float>(dv[j])).to_vector<bf16>());
    }
    dst += dst_step;
  }
}

static __attribute__((noinline)) void ingest(const uint8_t *restrict in, int t0, int ntok, int h, int vcol,
                                             bf16 *restrict kq, bf16 *restrict vb, float *restrict scr,
                                             bf16 *restrict tq) {
  const int qk_sb0 = ((h / GROUP) & 1) * 4;
  const int v_sb0 = vcol / 32;
  const uint8_t *vm = in + sizeof(int32_t) * V_OFF;
  const bf16 *ab = reinterpret_cast<const bf16 *>(in + sizeof(int32_t) * AB_OFF);
  if (ntok) {
    const int nn = ntok < SUB_MIN ? SUB_MIN : ntok;
    deq_rows_q8(in, QK_TOK_BYTES, qk_sb0, 4, tq, TQ_STEP, nn);
    deq_rows_q8(in + QK_K_OFF, QK_TOK_BYTES, qk_sb0, 4, tq + DK, TQ_STEP, nn);
    deq_rows_q8(vm, V_TOK_BYTES, v_sb0, 2, vb + t0 * VC, VC, nn);
    inv_norms(tq, tq + DK, ntok, scr + SCR_IQ);
    const float *siq = scr + SCR_IQ, *sik = scr + SCR_IQ + T;
    float *sa = scr + SCR_A + t0, *sb = scr + SCR_B + t0;
    bf16 *kr = kq + t0 * LANES;
    const bf16 *abh = ab + h;
    gdn_ingest_norm_asm(tq, tq + DK, siq, sik, kr, kr + CHUNK * LANES, nn, 2 * TQ_STEP - 192);
#pragma clang loop min_iteration_count(SUB_MIN)
    for (int t = 0; t < nn; t++, abh += AB_STEP) {
      *sa++ = (float)abh[0];
      *sb++ = (float)abh[B_OFF];
    }
  }
  for (int r = t0 + ntok; r < t0 + T; r++) {
    const vh z = aie::zeros<bf16, LANES>();
#pragma clang loop unroll(disable)
    for (int b = 0; b < KB; b++) {
      aie::store_v(kq + b * MAT + r * LANES, z);
      aie::store_v(kq + b * MAT + (CHUNK + r) * LANES, z);
    }
    aie::store_v(vb + r * VC, z);
    aie::store_v(vb + r * VC + LANES, z);
    scr[SCR_A + r] = scr[SCR_B + r] = 0.0f;
  }
}

static inline __attribute__((always_inline)) void make_pieces(const float *restrict lo, const float *restrict hi,
                                                              bf16 *restrict nat, const bf16 *restrict onehot,
                                                              bf16 *restrict pt0) {
#pragma clang loop unroll(disable)
  for (int h = 0; h < 2; h++) {
    const float *sl = lo + h * 2 * LANES * LANES, *sh = hi + h * 2 * LANES * LANES;
    gdn_pieces_asm(sl, sh, nat, 2 * LANES);
    gdn_transpose_asm(nat, nat + MAT, MAT / 2, onehot, 2, pt0 + h * 2 * MAT);
  }
}

static __attribute__((noinline)) void u_pieces(const float *restrict u, const float *restrict scr, bf16 *restrict nat) {
  const float *sr = scr + SCR_R;
  bf16 *d = nat;
#pragma clang loop min_iteration_count(CHUNK)
  for (int t = 0; t < CHUNK; t++) {
    const float r = *sr++;
    const auto [e, o] = aie::interleave_unzip(aie::load_v<LANES>(u), aie::load_v<LANES>(u + LANES), 1);
    aie::store_v(d, to_h(aie::mul(e, r).to_vector<float>()));
    aie::store_v(d + CHUNK * LANES, to_h(aie::mul(o, r).to_vector<float>()));
    u += VC, d += LANES;
  }
}

static inline __attribute__((always_inline)) void update(float *restrict lo, float *restrict hi, bf16 *restrict kq,
                                                         float *restrict xp, bf16 *restrict gm, bf16 *restrict tq,
                                                         const bf16 *restrict onehot, const float *restrict scr) {
  gdn_transpose_asm(kq, kq + MAT, 2 * MAT, onehot, KB / 2, tq);
  u_pieces(xp, scr, kq);
  gdn_transpose_asm(kq, kq + MAT / 2, MAT, onehot, U_PIECES, gm);
  gdn_upd1_asm(lo, hi, tq, gm, scr[SCR_G + CHUNK - 1]);
}

// Stream n16 x 16 int32 words on Core MS0 (p == nullptr streams zeros).
static __attribute__((noinline)) void put_ms_n16(const int32_t *restrict p, int n16) {
  const v16int32 z = (v16int32)aie::zeros<int32, 16>();
#pragma clang loop unroll(disable)
  for (int i = 0; i < n16; ++i) put_ms(p ? (v16int32)aie::load_v<16>(p + i * 16) : z, 0);
}

// Stream unit state (lo | hi) on MS0 in [2][8] overlapping 64B-aligned slices of 576 words (36 x 16).
static __attribute__((noinline)) void put_state(const float *restrict lo, const float *restrict hi) {
  const int32_t *lo32 = reinterpret_cast<const int32_t *>(lo);
  const int32_t *hi32 = reinterpret_cast<const int32_t *>(hi);
#pragma clang loop unroll(disable)
  for (int half = 0; half < 2; ++half) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < S_OUT_D2; ++i) {
      const int32_t *p = (half ? hi32 : lo32) + i * S_OUT_S2;
      if (!half) {
        put_ms_n16(p, 32);
        put_ms_n16(i < S_OUT_D2 - 1 ? p + S_OUT_S2 : hi32, 4);
      } else {
        put_ms_n16(i ? p - 64 : lo32 + S_HALF_WORDS - 64, 4);
        put_ms_n16(p, 32);
      }
    }
  }
}

constexpr unsigned LK_S_PROD = 48, LK_S_CONS = 49, LK_IN_PROD = 50, LK_IN_CONS = 51, LK_PEER_PROD = 52, LK_PEER_CONS = 53;

// Scatter one core's 144-word slice ([0..128): 8x16 qs; [128..136): 8 d; [136..144): 8 s) into out_q8[8][72].
static __attribute__((noinline)) void place_slice(int32_t *restrict out_q8, const int32_t *restrict slice, int src_r) {
#pragma clang loop unroll(disable)
  for (int t = 0; t < O_TOKS_CORE; ++t) {
    const int32_t *s = slice + t * 16;
    int32_t *o = out_q8 + t * Q8_BLOCK_WORDS;
    aie::store_v(o + src_r * 16, aie::load_v<8>(s));
    aie::store_v(o + src_r * 16 + 8, aie::load_v<8>(s + 8));
    o[64 + src_r] = slice[128 + t];
    o[68 + src_r] = slice[136 + t];
  }
}

// Copy src -> tx_buf (tq + TQ_PEER_TX_OFF), send 144 words on CT_MM2S_PEER, receive 144 words from SS0 into rx_buf.
static inline __attribute__((always_inline)) void ring_step(int32_t *tq32, const int32_t *src, int32_t *rx_buf) {
  int32_t *tx_buf = tq32 + TQ_PEER_TX_OFF;
#pragma clang loop unroll(disable)
  for (int i = 0; i < PEER_SLICE_WORDS / 16; ++i) aie::store_v(tx_buf + i * 16, aie::load_v<16>(src + i * 16));
  release(tq32, LK_PEER_CONS, 1);
#pragma clang loop unroll(disable)
  for (int i = 0; i < PEER_SLICE_WORDS / 16; ++i)
    aie::store_v(rx_buf + i * 16, aie::vector<int32, 16>(get_ss_v16int32(0)));
  acquire_greater_equal(tq32, LK_PEER_PROD, 1);
}

// Quantize o[0..31][64] fp32 -> 4 x 144-word slices in tq[0..576), run 6-hop 4-core ring exchange,
// assemble 8 complete Q8_1 rows (576 words) in tq[864..1440), and stream on MS0.
static __attribute__((noinline)) void emit_o_q8(const float *restrict o_fp32, int32_t *tq32, int my_r) {
  const vf v127 = aie::broadcast<float, LANES>(127.0f);
  const vf vneg127 = aie::broadcast<float, LANES>(-127.0f);
  int32_t *mine = tq32;
  int32_t *rx_buf = tq32 + TQ_PEER_TX_OFF + 144;
  int32_t *out_q8 = tq32 + TQ_PEER_TX_OFF + 288;

  // Quantize 32 tokens x 64 fp32 -> 4 x 144-word owner slices (all 32B-aligned stores)
#pragma clang loop unroll(disable)
  for (int tok = 0; tok < CHUNK; ++tok) {
    const int ow = tok >> 3, t = tok & 7;
    int32_t *sl = mine + ow * PEER_SLICE_WORDS;
    const float *src = o_fp32 + tok * VC;
    bf16 *d_dst = reinterpret_cast<bf16 *>(sl + 128 + t);
    bf16 *s_dst = reinterpret_cast<bf16 *>(sl + 136 + t);
#pragma clang loop unroll(disable)
    for (int sub = 0; sub < 2; ++sub) {
      const vf vf_v = aie::load_v<LANES>(src + sub * LANES);
      const float amax = aie::reduce_max(aie::max(vf_v, aie::neg(vf_v)));
      const bf16 d_b = bf16(amax * (1.0f / 127.0f));
      const float d_f = static_cast<float>(d_b);
      d_dst[sub] = d_b;
      const float inv_d = d_f == 0.0f ? 0.0f : aie::inv(d_f);
      const vf qf = aie::max(vneg127, aie::min(v127, aie::mul(vf_v, inv_d).to_vector<float>()));
      const aie::vector<int8_t, 32> q8 = aie::to_fixed<int32>(qf, 0).pack<int16>().pack<int8_t>();
      aie::store_v(reinterpret_cast<int8_t *>(sl + t * 16 + sub * 8), q8);
      s_dst[sub] = bf16(d_f * aie::reduce_add(aie::to_float<float>(q8, 0)));
    }
  }

  place_slice(out_q8, mine + my_r * PEER_SLICE_WORDS, my_r);
#pragma clang loop unroll(disable)
  for (int hops = 3; hops >= 1; --hops) {
    const int32_t *cur = mine + ((my_r + hops) & 3) * PEER_SLICE_WORDS;
    for (int h = 0; h < hops; ++h) {
      ring_step(tq32, cur, rx_buf);
      cur = rx_buf;
    }
    place_slice(out_q8, rx_buf, (my_r + 4 - hops) & 3);
  }
  put_ms_n16(out_q8, OUT_WORDS / 16);
}

struct Bufs {
  float *lo, *hi;
  uint8_t *in0;
  bf16 *pt0, *pt1, *ck, *tq;
  float *scr;
  int32_t *pp;

  inline __attribute__((always_inline)) uint8_t *in_get() const {
    acquire_greater_equal(in0, LK_IN_CONS, 1);
    return in0;
  }
  inline __attribute__((always_inline)) void in_put() const { release(in0, LK_IN_PROD, 1); }
};

static void prefill(const Bufs &bf, int L, int nr, int head0, int vcol) {
  const int nblk = (L + T - 1) / T;
  const int my_r = (vcol / DV) * 2 + (vcol % DV) / VC;
  float *scr = bf.scr;
  const bf16 *onehot = reinterpret_cast<const bf16 *>(scr + SCR_ONEHOT);
  bf16 *kq = bf.ck, *vb = bf.ck + BF16_PER_WORD * CK_VB;
  float *xp = reinterpret_cast<float *>(bf.pt0), *gm = reinterpret_cast<float *>(bf.pt1);

  float A[NR_MAX], dt_bias[NR_MAX];
  int V;
  {
    const uint8_t *pin = bf.in_get();
    const float *pre = reinterpret_cast<const float *>(pin + sizeof(int32_t) * AB_OFF);
    const int valid = reinterpret_cast<const int32_t *>(pre)[ABW_VALID - ABW_A];
    V = valid > 0 && valid < L ? valid : L;
    for (int j = 0; j < nr; j++) {
      const int h = head0 + j * HEAD_STEP;
      A[j] = pre[h * PRE_STRIDE];
      dt_bias[j] = pre[h * PRE_STRIDE + (ABW_DT - ABW_A)];
    }
    bf.in_put();
  }

#pragma clang loop min_iteration_count(NR_MIN)
  for (int j = 0; j < nr; j++) {
    const int h = head0 + j * HEAD_STEP;
    acquire_greater_equal(bf.lo, LK_S_CONS, 2);

#pragma clang loop min_iteration_count(1)
    for (int b0 = 0; b0 < nblk; b0 += 2) {
      const int nb = nblk - b0 < 2 ? 1 : 2;
      const int n = V - b0 * T < 0 ? 0 : V - b0 * T < CHUNK ? V - b0 * T : CHUNK;
      if (n) make_pieces(bf.lo, bf.hi, bf.tq, onehot, bf.pt0);
#pragma clang loop unroll(disable)
      for (int i = 0; i < 2; i++) {
        const int ntok = n - i * T < 0 ? 0 : n - i * T < T ? n - i * T : T;
        const uint8_t *pin = i < nb ? bf.in_get() : bf.in0;
        ingest(pin, i * T, ntok, h, vcol, kq, vb, scr, bf.tq);
        if (i < nb) bf.in_put();
      }
      if (n) {
        gates(A[j], dt_bias[j], n, scr);
        gdn_mmac_rows_asm(kq, bf.pt0, xp);
        gdn_yo_asm(xp, vb, scr, n);
        gdn_mmac_rows_asm(kq, kq, gm);
        gdn_coef_asm(gm, onehot, scr, n);
        gdn_sub_asm(xp, gm, n);
        emit_o_q8(xp + CHUNK * VC, reinterpret_cast<int32_t *>(bf.tq), my_r);
        update(bf.lo, bf.hi, kq, xp, bf.pt1, bf.tq, onehot, scr);
      } else {
        put_ms_n16(nullptr, OUT_WORDS / 16);
      }
    }

    put_state(bf.lo, bf.hi);
    release(bf.lo, LK_S_PROD, 2);
  }
}

}  // namespace gdn_prefill_q8

extern "C" __attribute__((minsize)) void gdn_prefill_q8_init(float *scr, int32_t *pp) {
  using namespace gdn_prefill_q8;
  for (int32_t i = 0; i < PP_LEN; i++) pp[i] = 0;
#pragma clang loop unroll(disable) vectorize(disable)
  for (int i = SCR_ONEHOT; i < SCR_WORDS; i++) reinterpret_cast<int32_t *>(scr)[i] = 0;
  uint16_t *onehot = reinterpret_cast<uint16_t *>(scr + SCR_ONEHOT);
#pragma clang loop unroll(disable) vectorize(disable)
  for (int c = 0; c < LANES; c++) onehot[c * LANES + c] = 0x3f80;
}

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" __attribute__((minsize)) void gdn_prefill_q8_core(float *slo, float *shi, uint8_t *in0, bfloat16 *pt0,
                                                             bfloat16 *pt1, bfloat16 *ck, bfloat16 *tq, float *scr,
                                                             const int32_t *rtp, int32_t *pp, int32_t nr, int32_t head0,
                                                             int32_t vcol, int32_t, int32_t, int32_t, int32_t, int32_t,
                                                             int32_t) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const gdn_prefill_q8::Bufs bf{slo, shi, in0, pt0, pt1, ck, tq, scr, pp};
  trace_sync0();
  gdn_prefill_q8::prefill(bf, rtp[gdn_prefill_q8::RTP_IDX_L], nr, head0, vcol);
  trace_sync1();
}
