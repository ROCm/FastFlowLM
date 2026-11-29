//===- gdn_prefill_mxint8.cc - the gated delta rule in chunks of CHUNK tokens, the units of one core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch: L = rtp[RTP_IDX_L] tokens on nr units (units, blocks of T tokens, locks and state layout
// as in gdn_prefill/bf16/kernel/gdn_prefill.cc). Input q, k, v rows are MXINT8 (33 B blocks of 32 along DK / DV);
// deq_block makes them bf16 per T block with the identity MX MMAC (exact), then the bf16 chunk math runs unchanged.
// A chunk is CHUNK = 2 T tokens.
// Any L >= 1 works: a last chunk of fewer tokens has null tokens. For a chunk (K^, Q^: the l2-normed keys and
// queries [CHUNK][DK] bf16; V [CHUNK][VC]; d, b: decay and beta of the tokens; S0: the state [DK k][VC v] fp32):
//
//   G_i = d_0 .. d_i,  E_ij = d_(j+1) .. d_i  (only factors <= 1)
//   X = K^ S0, P = Q^ S0                   MMAC: S0 in S0_PIECES bf16 pieces (1: hi only), [k block][VC v][LANES k]
//   KK = K^ K^^T, QK = Q^ K^^T             MMAC (exact bf16 operands)
//   Y_i = b_i v_i - b_i G_i X_i
//   u_i = Y_i - sum_{j<i} b_i E_ij KK_ij u_j           fp32 vector MAC (left-looking)
//   o_i = G_i P_i + sum_{j<=i} E_ij QK_ij u_j          fp32 vector MAC
//   S   = G_C S0 + K^^T U',  u'_j = (G_C / G_j) u_j     MMAC: accumulator k = state row k (VC lanes), vec = K^T
//                                                      row k (CHUNK tokens), matrix = U'^T in U_PIECES bf16 pieces
//
// The transposed pieces come from the natural pieces ([64 k][LANES v] bf16 = one MMAC matrix) by one-hot vecs:
// MMAC c gives the 64 k of column c in its 64 lanes (exact). A chunk with fewer tokens has null tokens
// (k = q = v = 0, beta = 0, decay = 1). The numbers come from gdn_prefill_mxint8_params.hpp (read-only).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "gdn_prefill_mxint8_params.hpp"

namespace gdn_prefill_mxint8 {

using bf16 = bfloat16;
using vf = aie::vector<float, LANES>;
using vh = aie::vector<bf16, LANES>;
using accf = aie::accum<accfloat, LANES>;

static_assert(CHUNK == LANES && CHUNK == 2 * T && VC == 2 * LANES && KB * LANES == DK && KB % 2 == 0);
static_assert(ROWS == 2 * LANES, "K^ and Q^ rows of a chunk are the 64 accumulators and the 64 n of a matrix");

constexpr int BF16_PER_WORD = 2;
constexpr int TQ_STEP = 2 * DK;                       // bf16 of a token in the dequantized q|k rows (q, then k)
constexpr int AB_STEP = BF16_PER_WORD * AB_WORDS / T; // bf16 of a token in the ab part
constexpr int B_OFF = V_HEADS;                        // bf16 of b in an ab token
constexpr int ROW = 2 * LANES;                        // fp32 of a result row (64 lanes of an accumulator)
constexpr float LOG2E = 1.44269504f;
constexpr int SUB_MIN = 4; // the fewest trips of the inner substitute loop
constexpr int32_t RSQRT_MAGIC = 0x5f375a86; // the first guess of 1 / sqrt(x): RSQRT_MAGIC - bits(x) / 2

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

// AIE4 has no accurate vector exp or log: 2^t from mul and add, ln(1 + e) as a series (as the old token-serial kernel).
/// 2^t for t in [-126, 126] (clamped; relative error 2e-7).
inline __attribute__((always_inline)) vf exp2_c(vf t) {
  constexpr float ROUND = 12582912.0f; // 1.5 2^23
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

/// 1 / d for d in [1, 2]: a linear guess, then three Newton steps.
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

/// The gates of a chunk with n tokens from scr[SCR_A], scr[SCR_B] (one lane a token): decay = exp(A softplus(a +
/// dt_bias)), beta = sigmoid(b) (the series of the old token-serial kernel); null tokens: decay 1, beta 0. Then
/// G_i = d_0 .. d_i, beta_i G_i and R_i = d_(i+1) .. d_(CHUNK-1).
static __attribute__((noinline)) void gates(float A, float dt_bias, int n, float *restrict scr) {
  const vf x = aie::add(aie::load_v<LANES>(scr + SCR_A), dt_bias);
  // -|x| = min(x, -x): aie::abs becomes a scalar lane loop (1 KB of code)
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
  // the lanes t >= n (null tokens): decay 1, beta 0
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

/// 1 / sqrt(sum x^2 + eps) of q (to iq[t]) and k (to iq[T + t]) of each token of a block: one vector of LANES.
static __attribute__((noinline)) void inv_norms(const bf16 *restrict q, const bf16 *restrict k, int ntok, float *restrict iq) {
  static_assert(2 * T == LANES, "q and k norms of a block fill one vector");
  float *ik = iq + T;
  // at least SUB_MIN tokens, else no pipelining: the extra tokens are in the block (T >= SUB_MIN), their values unused
  const int nn = ntok < SUB_MIN ? SUB_MIN : ntok;
#pragma clang loop min_iteration_count(SUB_MIN)
  for (int t = 0; t < nn; t++) {
    accf sq = aie::zeros<accfloat, LANES>();
    accf sk = aie::zeros<accfloat, LANES>();
#pragma unroll
    for (int i = 0; i < KB; i++) {
      sq = aie::mac_square(sq, aie::load_v<LANES>(q + i * LANES));
      sk = aie::mac_square(sk, aie::load_v<LANES>(k + i * LANES));
    }
    *iq++ = aie::reduce_add(sq.to_vector<float>());
    *ik++ = aie::reduce_add(sk.to_vector<float>());
    q += TQ_STEP, k += TQ_STEP;
  }
  // 1 / sqrt(x) of all lanes: a bit guess and 3 Newton steps (fp32 mul and fused msc, a CPU model is exact;
  // aie::invsqrt is a table unit). The lanes past ntok hold old values, unused.
  iq -= nn;
  const vf x = aie::add(aie::load_v<LANES>(iq), L2_EPS);
  const vf h = aie::mul(x, 0.5f).to_vector<float>();
  vf y = aie::sub(aie::broadcast<int32, LANES>(RSQRT_MAGIC), aie::downshift(x.cast_to<int32>(), 1)).cast_to<float>();
#pragma unroll
  for (int s = 0; s < 3; s++) {
    accf c(aie::broadcast<float, LANES>(1.5f));
    y = aie::mul(y, aie::msc(c, h, aie::mul(y, y).to_vector<float>()).to_vector<float>()).to_vector<float>();
  }
  aie::store_v(iq, y);
}

// Hand asm (asm/gen_deq_asm.py): the token loop, 6 cycles a token (at least 4 tokens): q, k, v pops, 5 MMAC
// (zero acc), 5 vst.conv; tq rows [q | k] contiguous, vr rows VC bf16 apart.
extern "C" void gdn_deq_asm(const uint8_t *qk, const uint8_t *vm, int nn, bf16 *tq, bf16 *vr, int qk_step,
                            int v_step);
static_assert(QK_K_OFF == 132 && TQ_STEP == 4 * 2 * LANES && VC == 2 * LANES && SUB_MIN >= 4, "gdn_deq_asm sizes");

/// MXINT8 to bf16 for the tokens 0 .. nn - 1 of a block, exact (the identity MX MMAC: m / 64 2^(E - 127) has 7 bits):
/// q, k of the core's head (a pop at qk, at qk + QK_K_OFF) to tq [T][q | k][DK]; the VC v of the unit (the first 2
/// blocks of a pop at vm) to the rows vr (VC bf16 apart). stage: put the identity into the matrix (once a chunk:
/// nothing between the 2 blocks of a chunk uses the matrix).
static __attribute__((noinline)) void deq_block(const uint8_t *restrict qk, const uint8_t *restrict vm, int nn,
                                         const uint8_t *restrict idm, bf16 *restrict tq, bf16 *restrict vr,
                                         bool stage) {
  static_assert(VC == 2 * MX_BLOCK && DK == 4 * MX_BLOCK, "a pop is a q (k) head; one MMAC vec is the v of a unit");
  if (stage) {
    fifo_state_t fb;
#pragma clang loop unroll(disable)
    for (unsigned j = 0; j < 32; j++) { // the 64 n of the identity, 2 a pop
      v128mxint8_ebs32_unaligned *pb = (v128mxint8_ebs32_unaligned *)(idm + j * MX_POP_BYTES);
      fifo_ld_reset(pb, fb);
      fifo_ld_pop_1d_byte_staging(pb, fb, 0, j);
    }
    staging_to_matrix_m64x64mxint8();
  }
  gdn_deq_asm(qk, vm, nn, tq, vr, QK_TOK_BYTES - QK_K_OFF, V_TOK_BYTES);
}

/// One input block of ntok tokens into the chunk rows t0 .. t0 + T - 1: K^ row r and Q^ row CHUNK + r of each k
/// block of kq ([KB][ROWS][LANES] bf16), the v rows of vb, a and b in the scratch. Rows after ntok: null tokens
/// (the block is not read there).
extern "C" void gdn_ingest_norm_asm(const bf16 *q, const bf16 *k, const float *siq, const float *sik, bf16 *kr, bf16 *qr, int nn, int qk_tail_bytes);
static __attribute__((noinline)) void ingest(const uint8_t *restrict in, int t0, int ntok, int h, int vcol,
                                      bf16 *restrict kq, bf16 *restrict vb, float *restrict scr, bf16 *restrict tq,
                                      const uint8_t *restrict idm) {
  // the q, k head of this core in the round: the v head of the round (vcol / DV) when the round has 2 (GROUP 1)
  const unsigned uv = (unsigned)vcol;
  const uint8_t *qk = in + (QK_ROUND == 2 ? uv / DV * QH_BYTES : 0);
  const uint8_t *vm = in + sizeof(int32_t) * V_OFF + uv / DV * VH_BYTES + (uv % DV) / MX_BLOCK * MX_BLOCK_BYTES;
  const bf16 *q = tq, *k = tq + DK;
  const bf16 *ab = (const bf16 *)(in + sizeof(int32_t) * AB_OFF);
  if (ntok) {
    deq_block(qk, vm, ntok < SUB_MIN ? SUB_MIN : ntok, idm, tq, vb + t0 * VC, t0 == 0);
    inv_norms(q, k, ntok, scr + SCR_IQ);
    // walking pointers and at least SUB_MIN tokens, else no pipelining: the extra tokens are in the block, their
    // rows are null rows (zeroed below)
    const int nn = ntok < SUB_MIN ? SUB_MIN : ntok;
    const float *siq = scr + SCR_IQ, *sik = scr + SCR_IQ + T;
    float *sa = scr + SCR_A + t0, *sb = scr + SCR_B + t0;
    bf16 *kr = kq + t0 * LANES;
    const bf16 *abh = ab + h;
    if constexpr (KB == 4 && DK == 128 && CHUNK == 32 && LANES == 32 && MAT == 2048 && SUB_MIN == 4)
      gdn_ingest_norm_asm(q, k, siq, sik, kr, kr + CHUNK * LANES, nn, 2 * TQ_STEP - 192);
    else {
#pragma clang loop min_iteration_count(SUB_MIN)
      for (int t = 0; t < nn; t++) {
        const float iq = *siq++, ik = *sik++;
#pragma unroll
        for (int b = 0; b < KB; b++) {
          const vf kf = to_f(aie::load_v<LANES>(k + b * LANES));
          const vf qf = to_f(aie::load_v<LANES>(q + b * LANES));
          const vh qr = aie::mul(qf, iq).to_vector<bf16>();
          aie::store_v(kr + b * MAT, aie::mul(kf, ik).to_vector<bf16>());
          aie::store_v(kr + b * MAT + CHUNK * LANES, aie::mul(qr, bf16(Q_SCALE)).to_vector<bf16>());
        }
        q += TQ_STEP, k += TQ_STEP, kr += LANES;
      }
    }
#pragma clang loop min_iteration_count(SUB_MIN)
    for (int t = 0; t < nn; t++, abh += AB_STEP) {
      *sa++ = (float)abh[0];
      *sb++ = (float)abh[B_OFF];
    }
  }
  for (int r = t0 + ntok; r < t0 + T; r++) {
#pragma unroll
    for (int b = 0; b < KB; b++) {
      aie::store_v(kq + b * MAT + r * LANES, aie::zeros<bf16, LANES>());
      aie::store_v(kq + b * MAT + (CHUNK + r) * LANES, aie::zeros<bf16, LANES>());
    }
    aie::store_v(vb + r * VC, aie::zeros<bf16, LANES>());
    aie::store_v(vb + r * VC + LANES, aie::zeros<bf16, LANES>());
    scr[SCR_A + r] = scr[SCR_B + r] = 0.0f;
  }
}

/// out[r] (ROW fp32) = sum over the k blocks b of vec row r of block b against the matrix m + b MAT.
/// vec: [KB][ROWS][LANES] bf16. The ROWS accumulators stay in registers (two groups of LANES, as the M tiles
/// of mm: a loop of 64 does not unroll). out can be m (stored last). Keep this loop plain: one matrix a trip.
extern "C" void gdn_mmac_rows_asm(const bf16 *vec, const bf16 *m, float *out);
static __attribute__((noinline)) void mmac_rows_c(const bf16 *vec, const bf16 *m, float *out) {
  v64accfloat acc[2][LANES];
#pragma unroll
  for (int g = 0; g < 2; g++)
#pragma unroll
    for (int r = 0; r < LANES; r++)
      acc[g][r] = undef_v64accfloat();
  int zero = 1;
  // The staging of the next matrix goes under the MMACs of this one (the last trip stages matrix 0 again: not used).
  load_staging((v64bfloat16 *)m);
#pragma clang loop unroll(disable)
  for (int b = 0; b < KB; b++) {
    staging_to_matrix_m32x64bfloat16();
    load_staging((v64bfloat16 *)(m + ((b + 1) & (KB - 1)) * MAT));
#pragma unroll
    for (int g = 0; g < 2; g++) {
      const bf16 *x = vec + b * MAT + g * LANES * LANES;
#pragma unroll
      for (int r = 0; r < LANES; r++)
        acc[g][r] = mac_conf(*(const v32bfloat16 *)(x + r * LANES), acc[g][r], zero);
    }
    zero = 0;
  }
#pragma unroll
  for (int g = 0; g < 2; g++)
#pragma unroll
    for (int r = 0; r < LANES; r++)
      aie::store_v(out + (g * LANES + r) * ROW, aie::accum<accfloat, ROW>(acc[g][r]).to_vector<float>());
}

/// The staging of an MMAC matrix ([64 n][LANES k] bf16): rows 0 .. LANES - 1 from a, rows LANES .. from b.
inline __attribute__((always_inline)) void stage(const bf16 *a, const bf16 *b) {
#pragma unroll
  for (int i = 0; i < 16; i++) {
    insert_staging(*(const v64bfloat16 *)(a + i * ROW), i);
    insert_staging(*(const v64bfloat16 *)(b + i * ROW), 16 + i);
  }
}

/// n one-hot transposes: block i = rows a + i s (LANES rows: the even outputs) and b + i s (the odd outputs),
/// [LANES][LANES] bf16 each. MMAC c with the one-hot vec c gives column c of both in its 64 lanes: row c of
/// d + i MAT ([LANES][ROW] bf16) = column c of the a rows, then of the b rows (one 128-byte store).
extern "C" void gdn_transpose_asm(const bf16 *a, const bf16 *b, int s, const bf16 *onehot, int n, bf16 *d);
static __attribute__((noinline)) void transpose_c(const bf16 *restrict a, const bf16 *restrict b, int s,
                                         const bf16 *restrict onehot, int n, bf16 *restrict d, int zero) {
  // the staging of the next block goes under the MMACs of this one (the last trip stages block 0 again: not used)
  stage(a, b);
#pragma clang loop unroll(disable)
  for (int i = 0; i < n; i++) {
    staging_to_matrix_m32x64bfloat16();
    const int nx = (i + 1 < n ? i + 1 : 0) * s;
    stage(a + nx, b + nx);
    // zero (= 0, not known here) makes Peano load the one-hot vecs again each block: else it keeps them in
    // registers and on the stack (a serial reload chain)
    const bf16 *oh = onehot + i * zero;
    v64accfloat acc[LANES];
#pragma unroll
    for (int c = 0; c < LANES; c++)
      acc[c] = mac_conf(*(const v32bfloat16 *)(oh + c * LANES), undef_v64accfloat(), 1);
#pragma unroll
    for (int c = 0; c < LANES; c++)
      aie::store_v(d + c * ROW, aie::accum<accfloat, ROW>(acc[c]).to_vector<bf16>());
    d += MAT;
  }
}

// Hand asm (asm/gen_pieces_asm.py): the k loop of make_pieces for S0_PIECES 1, 4 cycles a k (the shuffle bound)
extern "C" void gdn_pieces_asm(const float *sl, const float *sh, bf16 *d, int n);
static_assert(MAT == 2048 && LANES == 32, "gdn_pieces_asm sizes");

/// The 2 bf16 pieces of the state (lo: v 0 .. LANES - 1, hi: the next LANES v; [DK k][LANES v] fp32 each) as MMAC
/// matrices: pt0 (hi piece), pt1 (lo piece) = [KB][VC v][LANES k]. nat: room for 4 matrices. S0_PIECES 1: pt0 only.
static __attribute__((noinline)) void make_pieces(const float *restrict lo, const float *restrict hi, bf16 *restrict nat,
                                           const bf16 *restrict onehot, bf16 *restrict pt0, bf16 *restrict pt1) {
#pragma clang loop unroll(disable)
  for (int h = 0; h < 2; h++) {
    // 2 k blocks: the rows of the even v (lo | hi lanes 0, 2, ..) and of the odd v of each piece to nat (even hi,
    // odd hi, even lo, odd lo: one matrix each); the transposes then give 2 v rows a store. Walking pointers.
    const float *sl = lo + h * 2 * LANES * LANES, *sh = hi + h * 2 * LANES * LANES;
    bf16 *d = nat;
    if constexpr (S0_PIECES == 1)
      gdn_pieces_asm(sl, sh, d, 2 * LANES);
    else
#pragma clang loop min_iteration_count(2 * LANES)
    for (int k = 0; k < 2 * LANES; k++) {
      const auto [e, o] = aie::interleave_unzip(aie::load_v<LANES>(sl), aie::load_v<LANES>(sh), 1);
      const vh pe = to_h(e), po = to_h(o);
      aie::store_v(d, pe);
      aie::store_v(d + MAT, po);
      if constexpr (S0_PIECES == 2) {
        aie::store_v(d + 2 * MAT, to_h(aie::sub(e, to_f(pe))));
        aie::store_v(d + 3 * MAT, to_h(aie::sub(o, to_f(po))));
      }
      sl += LANES, sh += LANES, d += LANES;
    }
    if constexpr (CHUNK == 32 && ROW == 64 && LANES == 32) gdn_transpose_asm(nat, nat + MAT, MAT / 2, onehot, 2, pt0 + h * 2 * MAT); else transpose_c(nat, nat + MAT, MAT / 2, onehot, 2, pt0 + h * 2 * MAT, 0);
    if constexpr (S0_PIECES == 2) {
      if constexpr (CHUNK == 32 && ROW == 64 && LANES == 32) gdn_transpose_asm(nat + 2 * MAT, nat + 3 * MAT, MAT / 2, onehot, 2, pt1 + h * 2 * MAT); else transpose_c(nat + 2 * MAT, nat + 3 * MAT, MAT / 2, onehot, 2, pt1 + h * 2 * MAT, 0);
    }
  }
}

/// The coefficient rows in place (g: [ROWS][ROW] fp32, lanes 0 .. CHUNK - 1 = j): row i (K^_i K^_j) becomes
/// b_i E_ij K^_i K^_j for j < i (else 0); row CHUNK + i (Q^_i K^_j) becomes E_ij Q^_i K^_j for j <= i (else 0).
static __attribute__((noinline)) void coef_rows(float *restrict g, const bf16 *restrict onehot, const float *restrict scr,
                                         int n) {
  // at least SUB_MIN rows (the rows of null tokens are 0 and stay 0), walking pointers: else no pipelining
  vf e = aie::zeros<float, LANES>();
  const float *sd = scr + SCR_DECAY, *sb = scr + SCR_BETA;
  const bf16 *oh = onehot;
  float *gk = g, *gq = g + CHUNK * ROW;
  const int nn = n < SUB_MIN ? SUB_MIN : n;
#pragma clang loop min_iteration_count(SUB_MIN)
  for (int i = 0; i < nn; i++) {
    const vf ep = aie::mul(e, *sd++).to_vector<float>(); // E_ij, j < i
    e = aie::add(ep, to_f(aie::load_v<LANES>(oh)));      // E_ii = 1
    const vf a = aie::mul(ep, *sb++).to_vector<float>();
    gq[CHUNK] = gq[i]; // E_ii Q^_i K^_i: the last term of o_i (substitute)
    aie::store_v(gk, aie::mul(a, aie::load_v<LANES>(gk)).to_vector<float>());
    aie::store_v(gq, aie::mul(ep, aie::load_v<LANES>(gq)).to_vector<float>());
    oh += LANES, gk += ROW, gq += ROW;
  }
}

/// In place in xp ([ROWS][VC] fp32: X rows, then P rows, of the hi piece; xl: the same of the lo piece), for the
/// n tokens of the chunk: Y_t = b_t v_t - b_t G_t X_t, and G_t P_t. The rows of the null tokens are zeros (X, P
/// of a zero vec) and stay.
static __attribute__((noinline)) void init_yo(float *restrict x, float *restrict p, const float *restrict lx,
                                       const float *restrict lp, const bf16 *restrict vb, const float *restrict scr,
                                       int n) {
  // walking pointers and one restrict pointer per stream: else Peano does not pipeline (32-65 cycles a token)
  const float *sb = scr + SCR_BETA, *sbg = scr + SCR_BG, *sg = scr + SCR_G;
  // at least SUB_MIN tokens (null tokens: v = X = P = 0, beta = 0 give zero rows), else no pipelining
  const int nn = n < SUB_MIN ? SUB_MIN : n;
#pragma clang loop min_iteration_count(SUB_MIN)
  for (int t = 0; t < nn; t++) {
    const float b = *sb++, bg = *sbg++, g = *sg++;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const auto v = to_f(aie::load_v<LANES>(vb)), x0 = aie::load_v<LANES>(x), p0 = aie::load_v<LANES>(p);
      accf y = aie::mul(v, b);
      y = aie::msc(y, x0, bg);
      if constexpr (S0_PIECES == 2) {
        y = aie::msc(y, aie::load_v<LANES>(lx), bg);
        aie::store_v(p, aie::mul(aie::add(p0, aie::load_v<LANES>(lp)), g).to_vector<float>());
      } else {
        aie::store_v(p, aie::mul(p0, g).to_vector<float>());
      }
      aie::store_v(x, y.to_vector<float>());
      vb += LANES, x += LANES, lx += LANES, p += LANES, lp += LANES;
    }
  }
}

/// The forward substitution, left-looking, in place in xp: u_i = Y_i - sum_{j<i} ca_ij u_j (rows 0 .. CHUNK - 1),
/// o_i = G_i P_i + sum_{j<=i} cq_ij u_j (rows CHUNK ..), for the n >= 1 tokens of the chunk; g: the coefficient rows
/// of coef_rows. Hand asm (asm/gen_sub_asm.py): 2 j a trip (at least SUB_MIN j), fp32 fused msc / mac in the order
/// of the old C loop (u: j = 0, 1, ..; o: the same, then + cq_ii u_i).
extern "C" void gdn_coef_asm(float *g, const bf16 *onehot, const float *scr, int n);
extern "C" void gdn_yo_asm(float *xp, const bf16 *vb, const float *scr, int n);
extern "C" void gdn_sub_asm(float *xp, const float *g, int n);
static_assert(CHUNK == 32 && VC == 64 && ROW == 64 && SUB_MIN == 4, "gdn_sub_asm sizes");

/// d = c s, S_HALF_WORDS fp32, 4 vectors a trip. d = s is allowed: each vector is read before it is written.
/// restrict d and s: else Peano keeps the loads of a trip after the stores of the trip before (no pipelining).
static __attribute__((noinline)) void scale_half(float *restrict d, const float *restrict s, float c) {
  static_assert(S_HALF_WORDS % (4 * LANES) == 0);
#pragma clang loop min_iteration_count(S_HALF_WORDS / LANES / 4)
  for (int w = 0; w < S_HALF_WORDS; w += 4 * LANES) {
#pragma unroll
    for (int j = 0; j < 4; j++) aie::store_v(d + j * LANES, aie::mul(aie::load_v<LANES>(s + j * LANES), c).to_vector<float>());
    s += 4 * LANES, d += 4 * LANES;
  }
}

/// The U_PIECES bf16 pieces of u'_t = R_t u_t (u: [CHUNK][VC] fp32) as MMAC matrices: nat + p MAT =
/// [even v | odd v][CHUNK t][LANES] (n = half CHUNK + t), so that a one-hot transpose gives [VC v][CHUNK t].
static __attribute__((noinline)) void u_pieces(const float *restrict u, const float *restrict scr, bf16 *restrict nat) {
  // walking pointers: with indexed addresses Peano does not pipeline the loop (35 cycles a token)
  const float *sr = scr + SCR_R;
  bf16 *d = nat;
#pragma clang loop min_iteration_count(CHUNK)
  for (int t = 0; t < CHUNK; t++) {
    const float r = *sr++;
    const auto [e, o] = aie::interleave_unzip(aie::load_v<LANES>(u), aie::load_v<LANES>(u + LANES), 1);
    vf x[2] = {aie::mul(e, r).to_vector<float>(), aie::mul(o, r).to_vector<float>()};
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int p = 0; p < U_PIECES; p++) {
        const vh q = to_h(x[h]);
        aie::store_v(d + h * CHUNK * LANES + p * MAT, q);
        x[h] = aie::sub(x[h], to_f(q));
      }
    }
    u += VC, d += LANES;
  }
}

/// LANES state rows k (an accumulator = lo row | hi row = the VC lanes) += the K^T rows kt + i ROW ([CHUNK t] each)
/// against the u' matrix m ([VC v][CHUNK t], 1 bf16 piece: proposal decision 7).
static __attribute__((noinline)) void upd_col(float *restrict dl, float *restrict dh, const float *restrict sl,
                                        const float *restrict sh, const bf16 *restrict kt, float gl) {
#pragma clang loop min_iteration_count(LANES)
  for (int i = 0; i < LANES; i++) {
    accf al(aie::mul(aie::load_v<LANES>(sl), gl).to_vector<float>());
    accf ah(aie::mul(aie::load_v<LANES>(sh), gl).to_vector<float>());
    v64accfloat a = mac_conf(*(const v32bfloat16 *)kt, concat(al.to_native(), ah.to_native()), 0);
    *(v32accfloat *)dl = extract_v32accfloat(a, 0);
    *(v32accfloat *)dh = extract_v32accfloat(a, 1);
    sl += LANES, sh += LANES, dl += LANES, dh += LANES, kt += ROW;
  }
}

static __attribute__((noinline)) void upd_rows(float *restrict lo, float *restrict hi, const bf16 *restrict kt,
                                        const bf16 *restrict m) {
  static_assert(U_PIECES == 1, "upd_rows is single-piece");
  v64accfloat acc[LANES];
#pragma unroll
  for (int i = 0; i < LANES; i++)
    acc[i] = concat(*(const v32accfloat *)(lo + i * LANES), *(const v32accfloat *)(hi + i * LANES));
  load_staging((v64bfloat16 *)m);
  staging_to_matrix_m32x64bfloat16();
#pragma unroll
  for (int i = 0; i < LANES; i++)
    acc[i] = mac_conf(*(const v32bfloat16 *)(kt + i * ROW), acc[i], 0);
#pragma unroll
  for (int i = 0; i < LANES; i++) {
    *(v32accfloat *)(lo + i * LANES) = extract_v32accfloat(acc[i], 0);
    *(v32accfloat *)(hi + i * LANES) = extract_v32accfloat(acc[i], 1);
  }
}

/// The state update of a chunk on the MMAC: S = G_C S + K^^T U', u'_t = R_t u_t in U_PIECES bf16 pieces.
/// kq: K^ | Q^ rows (then the place of the natural u' pieces); xp: the u rows, then the place of K^^T (the o
/// rows are sent); gm: the place of the transposed u' pieces.
static __attribute__((noinline)) void update(float *restrict lo, float *restrict hi, bf16 *restrict kq, float *restrict xp,
                                      bf16 *restrict gm, bf16 *restrict tq, const bf16 *restrict onehot, const float *restrict scr) {
  bf16 *kt = TQ_WORDS * 2 >= (KB / 2) * MAT ? tq : (bf16 *)(xp + CHUNK * VC);
  if constexpr (CHUNK == 32 && ROW == 64 && LANES == 32) gdn_transpose_asm(kq, kq + MAT, 2 * MAT, onehot, KB / 2, kt); else transpose_c(kq, kq + MAT, 2 * MAT, onehot, KB / 2, kt, 0);
  u_pieces(xp, scr, kq);
  if constexpr (CHUNK == 32 && ROW == 64 && LANES == 32) gdn_transpose_asm(kq, kq + MAT / 2, MAT, onehot, U_PIECES, gm); else transpose_c(kq, kq + MAT / 2, MAT, onehot, U_PIECES, gm, 0);
  const float gl = scr[SCR_G + CHUNK - 1];
  if constexpr (U_PIECES == 1) {
    load_staging((v64bfloat16 *)gm);
    staging_to_matrix_m32x64bfloat16();
#pragma clang loop unroll(disable)
    for (int b = 0; b < KB; b++) {
      float *pl = lo + b * LANES * LANES, *ph = hi + b * LANES * LANES;
      upd_col(pl, ph, pl, ph, kt + b / 2 * MAT + b % 2 * LANES, gl);
    }
  } else {
    scale_half(lo, lo, gl);
    scale_half(hi, hi, gl);
#pragma clang loop unroll(disable)
    for (int b = 0; b < KB; b++)
      upd_rows(lo + b * LANES * LANES, hi + b * LANES * LANES, kt + b / 2 * MAT + b % 2 * LANES, gm);
  }
}

/// CHUNK rows of o (fp32, VC apart; step 0: row o again) to an output slot: [CHUNK][VC / 32 MX36 units], by the
/// conversion of the store FIFO (each push: 64 values = 2 units of [E][8 int8] x 4).
extern "C" void gdn_o_asm(const float *o, int8_t *out, int rows);
static __attribute__((noinline)) void o_chunk(int32_t *restrict out, const float *restrict o, int step) {
  if constexpr (CHUNK == 32 && VC == 64) {
    if (step == VC) {
      gdn_o_asm(o, (int8_t *)out, CHUNK);
      return;
    }
  }
  static_assert(VC == 64 && OUT_WORDS * 4 == CHUNK * 2 * MX36_BYTES);
  v64mxint8_ebs32_unaligned *p = (v64mxint8_ebs32_unaligned *)out;
  fifo_state_t fs;
  fifo_st_reset(fs);
#pragma clang loop min_iteration_count(CHUNK / 4)
  for (int t = 0; t < CHUNK; t += 4) { // 4 rows a trip: the loads and converts overlap
    const v64accfloat a0 = concat(*(const v32accfloat *)o, *(const v32accfloat *)(o + LANES));
    const v64accfloat a1 = concat(*(const v32accfloat *)(o + step), *(const v32accfloat *)(o + step + LANES));
    const v64accfloat a2 = concat(*(const v32accfloat *)(o + 2 * step), *(const v32accfloat *)(o + 2 * step + LANES));
    const v64accfloat a3 = concat(*(const v32accfloat *)(o + 3 * step), *(const v32accfloat *)(o + 3 * step + LANES));
    fifo_st_push_conv_v64mxint8_ebs32(p, a0, fs);
    fifo_st_push_conv_v64mxint8_ebs32(p, a1, fs);
    fifo_st_push_conv_v64mxint8_ebs32(p, a2, fs);
    fifo_st_push_conv_v64mxint8_ebs32(p, a3, fs);
    o += 4 * step;
  }
  fifo_st_flush(p, fs);
}

/// Slot j of the unit state: the words [S_SLOT_STEP j, S_SLOT_STEP j + OUT_WORDS) of lo | hi.
static __attribute__((noinline)) void copy_slot(int32_t *restrict dst, const float *restrict lo, const float *restrict hi, int j) {
  static_assert(OUT_WORDS % LANES == 0 && S_SLOT_STEP % LANES == 0 && S_HALF_WORDS % LANES == 0);
  if constexpr (OUT_WORDS % (2 * LANES) == 0 && S_HALF_WORDS % S_SLOT_STEP == OUT_WORDS / 2) {
    constexpr int H = OUT_WORDS / 2;
    const int g0 = j * S_SLOT_STEP, g1 = g0 + H;
    const float *restrict s0 = g0 < S_HALF_WORDS ? lo + g0 : hi + (g0 - S_HALF_WORDS);
    const float *restrict s1 = g1 < S_HALF_WORDS ? lo + g1 : hi + (g1 - S_HALF_WORDS);
    float *restrict d0 = (float *)dst, *restrict d1 = (float *)dst + H;
#pragma unroll
    for (int w = 0; w < H / LANES; w++) aie::store_v(d0 + w * LANES, aie::load_v<LANES>(s0 + w * LANES));
#pragma unroll
    for (int w = 0; w < H / LANES; w++) aie::store_v(d1 + w * LANES, aie::load_v<LANES>(s1 + w * LANES));
  } else {
    const int g = j * S_SLOT_STEP, nv = OUT_WORDS / LANES;
    const int nlo = g >= S_HALF_WORDS ? 0 : (S_HALF_WORDS - g) / LANES < nv ? (S_HALF_WORDS - g) / LANES : nv;
    float *d = (float *)dst;
    const float *s = lo + (nlo ? g : 0);
    for (int w = 0; w < nlo; w++, s += LANES, d += LANES) aie::store_v(d, aie::load_v<LANES>(s));
    s = hi + (nlo < nv ? g + nlo * LANES - S_HALF_WORDS : 0);
    for (int w = nlo; w < nv; w++, s += LANES, d += LANES) aie::store_v(d, aie::load_v<LANES>(s));
  }
}

/// The locks of the kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned s_prod, s_cons, in_prod, in_cons, out_prod, out_cons;
};

/// The L1 buffers of a core. One state unit, one input slot, two output slots (pp[PP_IDX_OUT] is the next).
struct Bufs {
  float *lo, *hi;
  uint8_t *in[2];
  int32_t *out[2];
  bf16 *pt0, *pt1, *ck, *tq;
  float *scr;
  int32_t *pp;
  const Locks &lk;

  inline __attribute__((always_inline)) uint8_t *in_get() const {
    acquire_greater_equal(in[pp[PP_IDX_IN]], lk.in_cons, 1);
    return in[pp[PP_IDX_IN]];
  }
  inline __attribute__((always_inline)) void in_put() const {
    release(in[pp[PP_IDX_IN]], lk.in_prod, 1);
    if constexpr (IN_SLOTS == 2)
      pp[PP_IDX_IN] ^= 1;
  }
  inline __attribute__((always_inline)) int32_t *out_get() const {
    acquire_greater_equal(out[pp[PP_IDX_OUT]], lk.out_prod, 1);
    return out[pp[PP_IDX_OUT]];
  }
  inline __attribute__((always_inline)) void out_put() const {
    release(out[pp[PP_IDX_OUT]], lk.out_cons, 1);
    pp[PP_IDX_OUT] ^= 1;
  }
};

/// One launch: L tokens on nr units, of which the first V are valid (V: word ABW_VALID of the pre block, 0 = L). The
/// tokens from V on are null tokens: the state is that after token V - 1, their o rows are zeros.
static void prefill(const Bufs &bf, int L, int nr, int head0, int vcol) {
  const int nblk = (L + T - 1) / T;
  float *scr = bf.scr;
  const bf16 *onehot = (const bf16 *)(scr + SCR_ONEHOT);
  bf16 *kq = bf.ck, *vb = bf.ck + BF16_PER_WORD * CK_VB;
  float *xp = (float *)bf.pt0, *gm = (float *)bf.pt1; // X, P and the Gram rows take the place of the pieces

  // The pre block: A and dt_bias of the heads of this core.
  float A[NR_MAX], dt_bias[NR_MAX];
  int V;
  {
    const uint8_t *pin = bf.in_get();
    const float *pre = (const float *)(pin + sizeof(int32_t) * AB_OFF);
    const int valid = ((const int32_t *)pre)[ABW_VALID - ABW_A];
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
    acquire_greater_equal(bf.lo, bf.lk.s_cons, 2); // the state locks count halves

#pragma clang loop min_iteration_count(1)
    for (int b0 = 0; b0 < nblk; b0 += 2) {
      // the input blocks of the chunk (1 or 2)
      const int nb = nblk - b0 < 2 ? 1 : 2;
      const int n = V - b0 * T < 0 ? 0 : V - b0 * T < CHUNK ? V - b0 * T : CHUNK;
      // a chunk past the valid tokens (n = 0): its inputs taken as null tokens, zero o rows (from the zero K^ rows
      // of kq), the state as it is
      if (n)
        make_pieces(bf.lo, bf.hi, (S0_PIECES == 1 && TQ_WORDS * 2 >= 2 * MAT) ? bf.tq : kq, onehot, bf.pt0, bf.pt1); // kq is free here: the natural pieces
#pragma clang loop unroll(disable)
      for (int i = 0; i < 2; i++) {
        const int ntok = n - i * T < 0 ? 0 : n - i * T < T ? n - i * T : T;
        const uint8_t *pin = i < nb ? bf.in_get() : bf.in[0];
        ingest(pin, i * T, ntok, h, vcol, kq, vb, scr, bf.tq, (const uint8_t *)(scr + SCR_IDM));
        if (i < nb)
          bf.in_put();
      }
      if (n) {
        gates(A[j], dt_bias[j], n, scr);
        if constexpr (KB == 4 && ROWS == 64 && LANES == 32 && ROW == 64 && MAT == 2048) gdn_mmac_rows_asm(kq, bf.pt0, xp); else mmac_rows_c(kq, bf.pt0, xp); // X, P of the hi piece
        if constexpr (S0_PIECES == 2)
          if constexpr (KB == 4 && ROWS == 64 && LANES == 32 && ROW == 64 && MAT == 2048) gdn_mmac_rows_asm(kq, bf.pt1, gm); else mmac_rows_c(kq, bf.pt1, gm); // X, P of the lo piece
        if constexpr (S0_PIECES == 1 && CHUNK == 32 && VC == 64 && LANES == 32 && SUB_MIN == 4 && SCR_BETA == 96 && SCR_G == 128 && SCR_BG == 160)
          gdn_yo_asm(xp, vb, scr, n);
        else
          init_yo(xp, xp + CHUNK * VC, gm, gm + CHUNK * VC, vb, scr, n);
        if constexpr (KB == 4 && ROWS == 64 && LANES == 32 && ROW == 64 && MAT == 2048) gdn_mmac_rows_asm(kq, kq, gm); else mmac_rows_c(kq, kq, gm);     // K^ K^^T, Q^ K^^T
        if constexpr (CHUNK == 32 && ROW == 64 && LANES == 32 && SUB_MIN == 4 && SCR_DECAY == 64 && SCR_BETA == 96)
          gdn_coef_asm(gm, onehot, scr, n);
        else
          coef_rows(gm, onehot, scr, n);
        gdn_sub_asm(xp, gm, n);
      }
      o_chunk(bf.out_get(), n ? xp + CHUNK * VC : (const float *)kq, n ? VC : 0); // rows past n: 0
      bf.out_put();
      if (n)
        update(bf.lo, bf.hi, kq, xp, bf.pt1, bf.tq, onehot, scr);
    }

    // The state out: S_SLOTS overlapping slots of lo | hi.
#pragma clang loop unroll(disable)
    for (int i = 0; i < S_SLOTS; i++) {
      copy_slot(bf.out_get(), bf.lo, bf.hi, i);
      bf.out_put();
    }
    release(bf.lo, bf.lk.s_prod, 2);
  }
}

} // namespace gdn_prefill_mxint8

/// One time, before the launch loop of the core: the ping-pong words = 0 and the one-hot vecs (bf16 1.0 at [c][c]).
extern "C" __attribute__((minsize)) void gdn_prefill_mxint8_init(float *scr, int32_t *pp) {
  using namespace gdn_prefill_mxint8;
  for (int32_t i = 0; i < PP_LEN; i++)
    pp[i] = 0;
#pragma clang loop unroll(disable) vectorize(disable)
  for (int i = SCR_ONEHOT; i < SCR_WORDS; i++) // the one-hot vecs and the MX identity
    ((int32_t *)scr)[i] = 0;
  uint16_t *onehot = (uint16_t *)(scr + SCR_ONEHOT);
#pragma clang loop unroll(disable) vectorize(disable)
  for (int c = 0; c < LANES; c++)
    onehot[c * LANES + c] = 0x3f80;
  // the identity of the MX MMAC, [64 n][2 blocks]: n < 32: block 0 has E 127 and m 64 (1.0) at k = n, block 1 is 0
  // (E 0); n >= 32: the other way round
  uint8_t *idm = (uint8_t *)(scr + SCR_IDM);
#pragma clang loop unroll(disable) vectorize(disable)
  for (int n = 0; n < 2 * MX_BLOCK; n++) {
    uint8_t *b = idm + n * 2 * MX_BLOCK_BYTES + n / MX_BLOCK * MX_BLOCK_BYTES;
    b[0] = 127;
    b[1 + n % MX_BLOCK] = 64;
  }
}

// Trace sync points (make trace): Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One launch of a core: rtp[RTP_IDX_L] tokens on nr units.
extern "C" __attribute__((minsize)) void gdn_prefill_mxint8_core(float *slo, float *shi, uint8_t *in0, uint8_t *in1, int32_t *out0, int32_t *out1,
                                       bfloat16 *pt0, bfloat16 *pt1, bfloat16 *ck, bfloat16 *tq,
                                       float *scr, const int32_t *rtp,
                                       int32_t *pp, int32_t nr, int32_t head0, int32_t vcol, int32_t s_prod,
                                       int32_t s_cons, int32_t in_prod, int32_t in_cons, int32_t out_prod,
                                       int32_t out_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const gdn_prefill_mxint8::Locks lk{(unsigned)s_prod,  (unsigned)s_cons,   (unsigned)in_prod,
                                    (unsigned)in_cons, (unsigned)out_prod, (unsigned)out_cons};
  const gdn_prefill_mxint8::Bufs bf{slo, shi, {in0, in1}, {out0, out1}, pt0, pt1, ck, tq, scr, pp, lk};
  trace_sync0();
  gdn_prefill_mxint8::prefill(bf, rtp[gdn_prefill_mxint8::RTP_IDX_L], nr, head0, vcol);
  trace_sync1();
}
