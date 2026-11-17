//===- attn_prefill_row.cc - prefill attention, 64 q rows a core --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One core of attn_prefill_row, one call a launch. The MMAC work is in the asm leaves of
// kernel/asm_row/attn_asm.s (kernel/asm_row/gen_attn_asm.py); the 64 accumulators hold a 64 x 64 tile between the calls.
//
// A launch: the header block (pos, L, key blocks, BD lengths) on stream port PORT_K; core (c, 0) releases the header
// lock (the uC of the column copies the BD lengths from the L1 header buffer). Then for each kv head:
//   transposer: the natural V images of each key block on PORT_K (all cores read them); core (block mod ROWS)
//     makes the V^T d tiles (one-hot x rows; [64 d][64 keys]) and sends them as out chunks (they go to the scratch
//     buffer in DDR; on the way back the mem tile gathers them to the image order [half][64 d][32 keys]);
//   rounds: the q block of the core (ROWS_Q rows = TOKENS tokens x GROUP q heads, step order) comes into L1;
//     for each pass of PASS key blocks (the block count of the class of the round is in the header): QK (K images on
//     PORT_K) + bias step + exp2 -> P in L1, then PV (V^T images on PORT_V, x = P) a d tile onto y (attn_ld,
//     attn_mm, attn_s), then the range check of l (rescale); then 1 / l, the sigmoid gate (HAS_GATE) and bf16 out, in 2
//     chunks. No HAS_GATE: no gate chunk; the out chunk (y / l) is written into P, and the gate locks are not used.
// Row r of a q block is token r / GROUP, q head r % GROUP. The numbers are in attn_prefill_row_params.hpp.
//
//===----------------------------------------------------------------------===//

#include "attn_prefill_row_params.hpp"

#include <aie_api/aie.hpp>
#include <stdint.h>

using namespace attn_prefill_row;
using bf16 = bfloat16;

extern "C" {
void attn_mm(const bf16 *x, const void *port, int steps, int cfg0);
void attn_mm2(const bf16 *x, const void *port, int unused, int cfg0);
void attn_ld(const float *y);
void attn_s(float *S);
void attn_exp(bf16 *P, const bf16 *xb, const bf16 *img, bf16 *P1, float c);
void attn_l(const bf16 *P, float *ones_l);
void attn_vt(bf16 *vt);
void attn_hdr(int32_t *dst, const void *port, int pairs);
}
// The leaves are part of this object (the include path of the kernel build has kernel/).
__asm__(".include \"asm_row/attn_asm.s\"");

namespace {
const void *const PORT_K = (const void *)0;  // header, natural V images, K images
const void *const PORT_V = (const void *)1;  // V^T images
constexpr int HALF_ELEMS = ROWS_Q * 32;      // bf16 of half a P block ([row][32 keys]) or of a matrix image
constexpr uint16_t BF16_ONE = 0x3f80, BF16_MASK = 0xc580;  // 1.0 and -4096 (a masked score: P = 0)
constexpr uint16_t BF16_RESCALE = 0xc380;                  // -256 = -RESCALE_RAW
static_assert(RESCALE_RAW == 256.0f);
// The PM holds 16 KiB and the asm leaves take 10.3 KiB: the code that runs a few times a q block is built for size.
#define COLD __attribute__((noinline, minsize))

/// The mask of 32 lanes: bit k is 1 for k < n.
inline __attribute__((always_inline)) uint32_t keep_bits(int n) { return n <= 0 ? 0u : n >= 32 ? ~0u : (1u << n) - 1u; }

/// Const tables (data memory). tab: the pieces of the bias image (piece k: lane 0 = 1, lanes MASK_LANE .. MASK_LANE +
/// k - 1 = BF16_MASK, lanes RS_LANE .. 31 = -RESCALE_RAW). xrow: the bias x row of token i (lane MASK_LANE + i = 1;
/// lane 0 gets the row bias; the lanes from RS_LANE count the rescales of the row).
struct Tables {
  uint16_t tab[(TOKENS + 1) * 32], xrow[TOKENS * 32];
};
constexpr Tables make_tables() {
  Tables t{};
  for (int k = 0; k <= TOKENS; k++)
    for (int i = 0; i < 32; i++)
      t.tab[k * 32 + i] = i == 0 ? BF16_ONE : i >= RS_LANE ? BF16_RESCALE : i >= MASK_LANE && i < MASK_LANE + k ? BF16_MASK : 0;
  for (int k = 0; k < TOKENS; k++)
    t.xrow[k * 32 + MASK_LANE + k] = BF16_ONE;
  return t;
}
alignas(aie::vector_decl_align) const Tables TABLES = make_tables();

/// The bias x rows of a q block: lane 0 = bf16(BIAS0 - m_ref[row]), lane MASK_LANE + token = 1; m_ref = the largest score
/// of key block 0 that the token of the row sees (keys 0 .. t0 + token). S: the scores of block 0, fp32 [row][64].
/// cnt[row] = 0: no rescale yet.
COLD void row_bias(const float *__restrict S, uint16_t *__restrict xb, uint16_t *__restrict cnt, int t0) {
  alignas(aie::vector_decl_align) float m[ROWS_Q];
  alignas(aie::vector_decl_align) bf16 b[ROWS_Q];
  const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
  for (int r = 0; r < ROWS_Q; r++) {
    aie::vector<float, 32> S0 = aie::load_v<32>(S + r * BLK), S1 = aie::load_v<32>(S + r * BLK + 32);
    const int lm = t0 + r / GROUP + 1;
    S0 = aie::select(ninf, S0, aie::mask<32>::from_uint32(keep_bits(lm)));
    S1 = aie::select(ninf, S1, aie::mask<32>::from_uint32(keep_bits(lm - 32)));
    m[r] = aie::reduce_max(aie::max(S0, S1));
  }
  for (int i = 0; i < ROWS_Q; i += 32) {
    aie::accum<accfloat, 32> B;
    B.from_vector(aie::sub(aie::broadcast<float, 32>(BIAS0), aie::load_v<32>(m + i)));
    aie::store_v(b + i, B.to_vector<bf16>());
    aie::store_v((int16 *)cnt + i, aie::zeros<int16, 32>());
  }
  const uint16_t *bu = (const uint16_t *)b;
  for (int r = 0; r < ROWS_Q; r++) {
    aie::store_v((int16 *)xb + r * 32, aie::load_v<32>((const int16 *)TABLES.xrow + (r / GROUP) * 32));
    xb[r * 32] = bu[r];
  }
}

/// Softmax range. The reference score of a row is from key block 0; a later score can be far above it. A row whose l is
/// above L_LIMIT: y and l times RESCALE = 2^-(SCORE_SCALE RESCALE_RAW), and one more lane (from RS_LANE) of its bias x
/// row gets a 1: the bias image has -RESCALE_RAW there, so the P of the later keys have the new scale (exact).
/// cnt[row]: the lanes in use (at most 32 - RS_LANE). Returns true when a row changed: the caller calls again.
COLD bool rescale(float *const *y, float *__restrict l, uint16_t *__restrict xb, uint16_t *__restrict cnt) {
  uint32_t any = 0;
  for (int i = 0; i < ROWS_Q; i += 32) {
    const aie::vector<float, 32> lv = aie::load_v<32>(l + i);
    const aie::mask<32> big = aie::lt(aie::broadcast<float, 32>(L_LIMIT), lv);
    const uint32_t bits = big.to_uint32();
    if (!bits)
      continue;
    any = bits;
    aie::store_v(l + i, aie::select(lv, aie::mul(lv, RESCALE).to_vector<float>(), big));
    for (int r = i; r < i + 32; r++) {
      if (!(bits >> (r - i) & 1))
        continue;
      const int c = cnt[r];
      cnt[r] = c + (c < 31 - RS_LANE);
      xb[r * 32 + RS_LANE + c] = BF16_ONE;
      for (int t = 0; t < 2 * TILES; t++) {
        float *__restrict p = y[t / 2] + r * 64 + (t & 1) * 32;
        aie::store_v(p, aie::mul(aie::load_v<32>(p), RESCALE).to_vector<float>());
      }
    }
  }
  return any != 0;
}

/// The bias image of a key block: piece n (key key0 + n) = tab[k], k = the tokens of the q block before the key
/// (they do not see it): lanes MASK_LANE .. MASK_LANE + k - 1 hold BF16_MASK.
__attribute__((noinline)) void mask_image(bf16 *__restrict img, const bf16 *__restrict tab, int key0, int t0) {
  for (int n = 0; n < BLK; n++) {
    const int d = key0 + n - t0, k = d < 0 ? 0 : d > TOKENS ? TOKENS : d;
    aie::store_v(img + n * 32, aie::load_v<32>(tab + k * 32));
  }
}

/// 64 rows of 2 x 32 keys: the keys from `valid` on hold no data (cache rows after pos + L): they are set to 0. The rows
/// are `row` elements apart, the 2 halves `half`: P of a key block [half][row][32 keys] (32, HALF_ELEMS); a V^T d
/// tile [64 d][64 keys] (BLK, 32). A half with no data: stores only (1 cycle a row); a part of a half: one AND a row.
__attribute__((noinline)) void zero_after(bf16 *__restrict P, int valid, int row, int half) {
  const aie::vector<int16, 32> zero = aie::zeros<int16, 32>();
  for (int h = 0; h < 2; h++) {
    const int n = valid - 32 * h;
    if (n >= 32)
      continue;
    bf16 *__restrict p = P + h * half;
    if (n <= 0) {
      for (int r = 0; r < ROWS_Q; r++)
        aie::store_v(p + r * row, zero.cast_to<bf16>());
      continue;
    }
    const aie::vector<int16, 32> keep = aie::select(zero, aie::broadcast<int16, 32>(-1), aie::mask<32>::from_uint32(keep_bits(n)));
    for (int r = 0; r < ROWS_Q; r++)
      aie::store_v(p + r * row, aie::bit_and(aie::load_v<32>(p + r * row).cast_to<int16>(), keep).cast_to<bf16>());
  }
}

/// out = y sigmoid(gate) / l over the gate, CHUNK_ROWS rows from row0. g: bf16 [row][HEAD_DIM]; y: [d tile][row][64].
/// One reciprocal a value: out = y / D, D = l (1 + 2^(-gate log2 e)). The guess 0x7EF311C7 - bits(D) is within 12 %;
/// 2 Newton steps (about 2e-4 relative). The code works on -D: a step is R (2 + (-D) R), with no vector constant.
/// A trip has 2 vectors = 2 chains that overlap: both gate loads first, both stores (in place) last.
__attribute__((noinline, unused)) void finalize(bf16 *__restrict g, float *const *y, const float *__restrict l, int row0) {
  const bf16 nl2e_hi = bf16(-1.4453125f);
  const bf16 nl2e_lo = bf16(-1.4426950408889634f + 1.4453125f);
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>((int32)0xFEF311C7);  // 0x7EF311C7 - bits(D) from bits(-D)
  for (int rv = 0; rv < CHUNK_ROWS * (HEAD_DIM / 64); rv++) {
    const int r = rv / (HEAD_DIM / 64), t = rv % (HEAD_DIM / 64);
    const float nl = -l[row0 + r];
    bf16 *__restrict pg = g + r * HEAD_DIM + t * 64;
    const float *__restrict py = y[t] + (row0 + r) * 64;
    const aie::vector<bf16, 32> G0 = aie::load_v<32>(pg), G1 = aie::load_v<32>(pg + 32);
    aie::accum<accfloat, 32> Z0 = aie::mul(G0, nl2e_hi), Z1 = aie::mul(G1, nl2e_hi);
    Z0 = aie::mac(Z0, G0, nl2e_lo);
    Z1 = aie::mac(Z1, G1, nl2e_lo);
    aie::vector<float, 32> D0 = aie::exp2<float>(aie::min(Z0.to_vector<float>(), 64.0f));
    aie::vector<float, 32> D1 = aie::exp2<float>(aie::min(Z1.to_vector<float>(), 64.0f));
    D0 = aie::mul(aie::add(D0, 1.0f), nl).to_vector<float>();
    D1 = aie::mul(aie::add(D1, 1.0f), nl).to_vector<float>();
    aie::vector<float, 32> R0 = aie::sub(magic, D0.cast_to<int32>()).cast_to<float>();
    aie::vector<float, 32> R1 = aie::sub(magic, D1.cast_to<int32>()).cast_to<float>();
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const aie::vector<float, 32> T0 = aie::add(aie::mul(D0, R0).to_vector<float>(), 2.0f);
      const aie::vector<float, 32> T1 = aie::add(aie::mul(D1, R1).to_vector<float>(), 2.0f);
      R0 = aie::mul(R0, T0).to_vector<float>();
      R1 = aie::mul(R1, T1).to_vector<float>();
    }
    const aie::accum<accfloat, 32> O0 = aie::mul(aie::load_v<32>(py), R0);
    const aie::accum<accfloat, 32> O1 = aie::mul(aie::load_v<32>(py + 32), R1);
    aie::store_v(pg, O0.to_vector<bf16>());
    aie::store_v(pg + 32, O1.to_vector<bf16>());
  }
}

/// No gate: out = y / l, CHUNK_ROWS rows from row0, into o (bf16 [row][HEAD_DIM], the P buffer). One reciprocal a row
/// (3 Newton steps from the guess of finalize(): 4e-8 relative), then HEAD_DIM / 32 products.
__attribute__((noinline, unused)) void finalize_plain(bf16 *__restrict o, float *const *y, const float *__restrict l, int row0) {
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>((int32)0xFEF311C7);  // as finalize(): from bits(-D)
  for (int r = 0; r < CHUNK_ROWS; r++) {
    const aie::vector<float, 32> D = aie::broadcast<float, 32>(-l[row0 + r]);
    aie::vector<float, 32> R = aie::sub(magic, D.cast_to<int32>()).cast_to<float>();
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const aie::vector<float, 32> T = aie::add(aie::mul(D, R).to_vector<float>(), 2.0f);
      R = aie::mul(R, T).to_vector<float>();
    }
    for (int t = 0; t < HEAD_DIM / 64; t++) {
      const float *__restrict py = y[t] + (row0 + r) * 64;
      bf16 *__restrict po = o + r * HEAD_DIM + t * 64;
      const aie::accum<accfloat, 32> O0 = aie::mul(aie::load_v<32>(py), R);
      const aie::accum<accfloat, 32> O1 = aie::mul(aie::load_v<32>(py + 32), R);
      aie::store_v(po, O0.to_vector<bf16>());
      aie::store_v(po + 32, O1.to_vector<bf16>());
    }
  }
}

/// The V^T of a kv head: all cores read the natural V images of each key block; the owner of a block sends its d tiles
/// ([64 d][64 keys] each, CHUNK_TILES a chunk; the mem tile gathers the image order for the rounds).
COLD void transpose(uint16_t *q, bf16 *P, int blocks, int row, int kv_end) {
  const aie::vector<bf16, 32> zero = aie::zeros<bf16, 32>();
  for (int i = 0; i < 2 * ROWS_Q; i++)  // one-hot x rows [2 steps][64 rows][32]: row a picks d = a of the tile
    aie::store_v((bf16 *)q + i * 32, zero);
  for (int a = 0; a < ROWS_Q; a++)
    q[((a >> 5) * ROWS_Q + a) * 32 + (a & 31)] = BF16_ONE;
  bool sent = false;  // an out chunk of this core is on its way: wait for it only before P is written again
  for (int b = 0; b < blocks; b++) {
    const bool mine = (b & (ROWS - 1)) == row;
    for (int t = 0; t < TILES; t++) {
      attn_mm2((const bf16 *)q, PORT_K, 0, 1);
      if (!mine)
        continue;
      if (sent && t % CHUNK_TILES == 0)
        acquire_greater_equal(P, CORE_LOCK_O_DONE, 1);
      bf16 *vt = P + (t % CHUNK_TILES) * 2 * HALF_ELEMS;
      const int valid = kv_end - BLK * b;  // keys of the block that hold data
      if (valid > 0)
        attn_vt(vt);
      if (valid < BLK)
        zero_after(vt, valid, BLK, 32);
      if (t % CHUNK_TILES == CHUNK_TILES - 1) {
        release(P, CORE_LOCK_O_CONS, 1);
        sent = true;
      }
    }
  }
  if (sent)
    acquire_greater_equal(P, CORE_LOCK_O_DONE, 1);
}
} // namespace

// Trace sync points (make trace): the start and the end of the launch. Peano moves a bare event0() past a call.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" __attribute__((minsize)) void attn_prefill_row_core(uint16_t *q, float *y0, float *y1, float *y2, float *y3, uint16_t *ol,
                                      uint16_t *Pu, uint16_t *imgu, uint16_t *xb, int32_t *hdr,
                                      int32_t col, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  float *const y[4] = {y0, y1, y2, y3};
  bf16 *const P = (bf16 *)Pu, *const img = (bf16 *)imgu;
  const bf16 *const tab = (const bf16 *)TABLES.tab;
  float *const l = (float *)ol + L_AT;
  uint16_t *const cnt = ol + CNT_AT;

  attn_hdr(hdr, PORT_K, HDR_PAIRS);
  if (row == 0)
    release(hdr, CORE_LOCK_HDR, 1);  // the uC of the column copies the BD lengths from the header buffer
  trace_sync0();
  aie::store_v((bf16 *)ol, aie::broadcast<bf16, 32>(bf16(1.0f)));  // the ones of the l MMAC
  const int pos = hdr[HDR_IDX_POS], L = hdr[HDR_IDX_L], blocks = hdr[HDR_IDX_BLOCKS];
  const int kv_end = pos + L;
  const int rounds = hdr[HDR_IDX_ROUNDS + col];  // from the host: a division by COLS is a library call here
  const int per = hdr[HDR_IDX_PER];              // rounds of a class
  const int gs = hdr[HDR_IDX_GSTRIDE];           // token groups from a core to the next one: COLS, or 1 (short call)
  const int tok0 = pos + (gs == 1 ? 0 : TOKENS * col);

  for (int h = hdr[HDR_IDX_HEADS]; h > 0; h--) {  // the kv heads of the column (short call: 1, column c runs head c)
    transpose(q, P, blocks, row, kv_end);
    release(q, CORE_LOCK_Q_PROD, 1);  // the q block of round 0 can come
    const int32_t *len = hdr + HDR_IDX_LEN + K_CLASSES * col;  // the K BD length of each class of rounds
    for (int j = 0, left = 0, nb = 0; j < rounds; j++) {
      if (left == 0)
        nb = *len++ >> BLOCK_SHIFT, left = per;  // the key blocks of the rounds of this class (host: class_blocks)
      left--;
      const int t0 = tok0 + TOKENS * gs * (ROWS * j + row);  // token i of the q block sees the keys 0 .. t0 + i
      acquire_greater_equal(q, CORE_LOCK_Q_CONS, 1);
      aie::store_v(l, aie::zeros<float, 32>());
      aie::store_v(l + 32, aie::zeros<float, 32>());
      int state = -1;  // the mask state of the bias image: 0 no key masked, 1 some, 2 all
      for (int b0 = 0; b0 < nb; b0 += PASS) {
        for (int b = b0; b < b0 + PASS; b++) {
          const int key0 = BLK * b;
          bf16 *Pb = P + (b - b0) * 2 * HALF_ELEMS;
          attn_mm((const bf16 *)q, PORT_K, STEPS, 1);
          if (b == 0) {
            attn_s((float *)P);
            row_bias((const float *)P, xb, cnt, t0);
          }
          if (key0 >= kv_end) {  // no key of the block holds data
            zero_after(Pb, 0, 32, HALF_ELEMS);
            continue;
          }
          const int s = key0 + BLK - 1 <= t0 ? 0 : key0 > t0 + TOKENS - 1 ? 2 : 1;
          if (s != state || s == 1)
            mask_image(img, tab, key0, t0);
          state = s;
          attn_exp(Pb, (const bf16 *)xb, img, Pb + HALF_ELEMS, SCORE_SCALE);
          if (key0 + BLK > kv_end)
            zero_after(Pb, kv_end - key0, 32, HALF_ELEMS);
          attn_l(Pb, (float *)ol);
        }
        for (int t = 0; t < TILES; t++) {
          if (b0 > 0)
            attn_ld(y[t]);  // the tile adds to y of the passes before
          attn_mm(P, PORT_V, 2 * PASS, b0 == 0);
          attn_s(y[t]);
        }
        for (int i = 0; i < 6 && rescale(y, l, xb, cnt); i++)  // 6: a pad core can have l = inf
          ;
      }
      if (j + 1 < rounds)
        release(q, CORE_LOCK_Q_PROD, 1);  // the next q block can come (after the gate chunks of this round)
      for (int chunk = 0; chunk < ROWS_Q / CHUNK_ROWS; chunk++) {
        if constexpr (HAS_GATE) {
          release(P, CORE_LOCK_G_PROD, 1);  // the gate chunk comes into P
          acquire_greater_equal(P, CORE_LOCK_G_CONS, 1);
          finalize(P, y, l, CHUNK_ROWS * chunk);
        } else {
          finalize_plain(P, y, l, CHUNK_ROWS * chunk);  // P is free: the out chunk is made in it
        }
        release(P, CORE_LOCK_O_CONS, 1);
        acquire_greater_equal(P, CORE_LOCK_O_DONE, 1);
      }
    }
  }
  trace_sync1();
}
