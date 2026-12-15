//===- vision_attn_row.cc - attention of the vision tower, row form -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one unit: QROWS q rows of one head against the key blocks of the
// image. The K and V^T images come on stream port PORT_KV in passes of up to
// PASS key blocks: the K images of the blocks, then the V^T images of each d
// tile. For each key block:
//
//   1. s = q K^T on the MMAC (attn_qk / attn_mm): the 64 x 64 score tile stays
//      in the 64 accumulators. q carries a 1 at MASK_D (K: 0 or MASKED). K is 1
//      at BIAS_D and MREF_D; q has BIAS0 and - ref there (ref = the score of
//      key 0 of the row, from the host): each score gets BIAS0 - ref.
//   2. P = 2^(s scale - 895) in bf16, straight from the accumulators (attn_expn).
//      With the bias: P = 2^(scale (s - ref) - P_SHIFT).
// Then for each d tile: y tile = P V^T on the MMAC (x = the P of the pass);
// the first pass stores it (attn_s), a later pass adds it to y (attn_merge).
// The ones lane of V^T gives l = sum of P. After a pass a row with a large l
// gets a smaller scale (rescale). At the end out = y / l.
// The leaves are hand asm (kernel/asm_row/gen_attn_asm.py). Between attn_qk and
// attn_exp the accumulators hold the scores: no fp32 arithmetic in C there.
// The numbers are in vision_attn_row_params.hpp (vision_attn/iron/vision_attn_row_design.py).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "vision_attn_row_params.hpp"

typedef bfloat16 bf16;

// The leaves are part of this object (the include path of the kernel build has kernel/).
#if defined(VISION_ATTN_FAST_3_2) && VISION_ATTN_FAST_3_2
__asm__(".include \"asm_row/attn_asm_fast.s\"");
#else
__asm__(".include \"asm_row/attn_asm.s\"");
#endif

extern "C" {
void attn_mm(const bf16 *x, const void *port, int steps, int cfg0);
void attn_mm_half(const bf16 *x, const void *port, int steps, int cfg0);
void attn_qk_expn_pass(const bf16 *x, const void *port, bf16 *p0, bf16 *p1, float c, int nb);
void attn_pv_2tile(const bf16 *p, const void *port, float *y0, float *y1, uint32_t *lmax, int steps, int merge);
void attn_expn(bf16 *P, const void *unused1, const void *unused2, bf16 *P1, float c);
void attn_s(float *S, uint32_t *lmax, float one);
void attn_merge(const float *y, uint32_t *lmax, float *out);
void attn_hdr(int32_t *dst, const void *port, int pairs);
}

namespace {
using namespace vision_attn_row;

static_assert(QROWS == 64 && BLK == 64 && PASS >= 3, "the MMAC tile is 64 x 64; a pass has 2 .. PASS blocks");
static_assert(QK_STEPS >= 3 && O_LD / 32 <= 2 * TILES, "attn_qk has 3 steps; out comes from the d tiles");

constexpr int TILE_LEN = QROWS * 64;      // fp32 of a y tile
constexpr int HALF_LEN = QROWS * 32;      // bf16 of the P of a key half
const void *const PORT = (const void *)(long)PORT_KV;
constexpr uint16_t BIAS0_BF16 = (uint16_t)(__builtin_bit_cast(uint32_t, BIAS0) >> 16);  // BIAS0 is exact in bf16
constexpr uint32_t INF_BITS = 0x7f800000u;  // a sum l at or above it (as bits) is not a number
static_assert(L_LANE < 32, "the leaves take the maximum of the lanes 0 .. 31 of a y tile");

/// Rescale tables (data memory). f[k] = RESCALE^k. bias[n]: the bias lane of a q row after n rescale steps, bf16 of
/// BIAS0 - RESCALE_RAW n (exact: the design checks RESCALE_MAX). steps[d]: the steps for a sum l with d exponent
/// bits above the target, ceil(d / (step in log2 units)) (the integer form of the design; a core has no fast multiply).
struct RescaleTab {
  float f[RESCALE_F_MAX + 1];
  uint16_t bias[RESCALE_MAX + 1];
  uint8_t steps[512];
  bool exact = true;
};
constexpr RescaleTab make_rescale_tab() {
  RescaleTab t{};
  t.f[0] = 1.0f;
  for (int d = 0; d < 512; d++)
    t.steps[d] = (uint8_t)((d * RESCALE_INV + (1 << RESCALE_INV_SHIFT) - 1) >> RESCALE_INV_SHIFT);
  for (int k = 1; k <= RESCALE_F_MAX; k++)
    t.f[k] = t.f[k - 1] * RESCALE;
  for (int n = 0; n <= RESCALE_MAX; n++) {
    const uint32_t u = __builtin_bit_cast(uint32_t, BIAS0 - RESCALE_RAW * (float)n);
    t.exact = t.exact && (u & 0xffffu) == 0;
    t.bias[n] = (uint16_t)(u >> 16);
  }
  return t;
}
constexpr RescaleTab RESCALE_TAB = make_rescale_tab();
static_assert(RESCALE_TAB.exact && RESCALE_TAB.bias[0] == BIAS0_BF16);

/// 1 / d for d > 0, on the vector unit: a bit-trick guess, then three Newton steps y = y (2 - d y).
inline __attribute__((always_inline)) aie::vector<float, 32> recip(aie::vector<float, 32> d) {
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>(0x7EF311C7);
  const aie::vector<float, 32> two = aie::broadcast<float, 32>(2.0f);
  aie::vector<float, 32> y = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
#pragma unroll
  for (int i = 0; i < 3; i++) {
    aie::vector<float, 32> t = aie::sub(two, aie::mul(d, y).to_vector<float>());
    y = aie::mul(y, t).to_vector<float>();
  }
  return y;
}

static_assert(Q_IDX_BIAS % 2 == 0 && Q_IDX_MREF == Q_IDX_BIAS + 1, "the bias and reference lanes are one word");

/// Softmax range. The reference of a row is its score of key 0; a later score can be far above it. A row with a sum
/// l >= 2^L_TARGET_EXP: y and l times RESCALE^k (k from the exponent of l: then l < 2^L_TARGET_EXP), and the bias lane
/// of its q row goes down by k RESCALE_RAW (RESCALE_TAB): the P of the later passes have the new scale (exact). The
/// word after the bias word of a q row counts the steps of the row (the host packs 0; K is 0 in these lanes).
/// yw: y as 32-bit words (l is positive: integer code on its bits).
__attribute__((noinline)) void rescale(uint32_t *yw, uint32_t *q) {
  for (int r = 0; r < QROWS; r++) {
    const int d = (int)(yw[(TILES - 1) * TILE_LEN + r * 64 + L_LANE] >> 23) - (126 + L_TARGET_EXP);
    if (d <= 0)
      continue;
    uint32_t *const w = q + Q_IDX_BIAS / 2 + r * 16;
    const int n0 = w[1];
    int k = RESCALE_TAB.steps[d];  // d < 512: the exponent field has 9 bits with the sign
    k = k < RESCALE_MAX - n0 ? k : RESCALE_MAX - n0;
    w[1] = n0 + k;
    w[0] = (w[0] & 0xffff0000u) | RESCALE_TAB.bias[n0 + k];
    while (k > 0) {  // (a loop with the step RESCALE_F_MAX gets a trip count with a 64-bit multiply: a library call)
      const int kk = k < RESCALE_F_MAX ? k : RESCALE_F_MAX;
      const float f = RESCALE_TAB.f[kk];
      k -= kk;
#pragma unroll
      for (int t = 0; t < 2 * TILES - 1; t++) {
        float *const p = (float *)yw + (t / 2) * TILE_LEN + r * 64 + (t & 1) * 32;
        aie::store_v(p, aie::mul(aie::load_v<32>(p), f).to_vector<float>());
      }
    }
  }
}

/// out = y / l as bf16 rows, O_LD apart. l of row r is lane L_LANE of the last d tile.
/// A row whose l is not a number (a P above the bf16 range: a score jump in one pass that is too large, section 7 of
/// NOTES.md): then all rows of the unit are NaN, so a host sees it in one value of the unit.
__attribute__((noinline)) void finalize(const float *__restrict y, bf16 *__restrict o) {
  alignas(aie::vector_decl_align) float l[QROWS];
  alignas(aie::vector_decl_align) float inv[QROWS];
  const float *__restrict yl = y + (TILES - 1) * TILE_LEN + L_LANE;
  // l is positive: its bits order as unsigned integers (infinity and NaN are above every number)
  uint32_t lmax = 0;
  for (int r = 0; r < QROWS; r++) {
    const float f = yl[r * 64];
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    l[r] = f;
    lmax = u > lmax ? u : lmax;
  }
  if (lmax >= INF_BITS) {
    for (int i = 0; i < QROWS * O_LD; i += 32)
      aie::store_v((uint16_t *)o + i, aie::broadcast<uint16_t, 32>(0x7fc0));
    return;
  }
  aie::store_v(inv, recip(aie::load_v<32>(l)));
  aie::store_v(inv + 32, recip(aie::load_v<32>(l + 32)));
  const float *__restrict y0 = y;
  const float *__restrict y1 = y + (O_LD > 64 ? TILE_LEN : 0);
  bf16 *__restrict po = o;
  for (int r = 0; r < QROWS; r++) {
    const float iv = inv[r];
#pragma unroll
    for (int j = 0; j < O_LD / 32; j++) {
      const float *__restrict yp = (j < 2 ? y0 : y1) + (j & 1) * 32;
      aie::store_v(po + 32 * j, aie::mul(aie::load_v<32>(yp), iv).to_vector<bf16>());
    }
    y0 += 64;
    if constexpr (O_LD > 64)
      y1 += 64;
    po += O_LD;
  }
}

/// out = 0: a unit with no valid q row.
__attribute__((noinline)) void zero_out(bf16 *__restrict o) {
  for (int i = 0; i < QROWS * O_LD; i += 32)
    aie::store_v(o + i, aie::zeros<bf16, 32>());
}

// Peano can move a load in front of an inline lock: the waits are calls.
__attribute__((noinline)) void lock_wait(bf16 *b, int32_t id) { acquire_greater_equal(b, id, 1); }

// Trace sync points (make trace): the start and the end of a unit.
__attribute__((noinline)) void trace_sync0() { event0(); }
__attribute__((noinline)) void trace_sync1() { event1(); }
__attribute__((noinline, minsize)) void zero_y(float *__restrict y) {
  const auto z = aie::zeros<float, 32>();
  for (int i = 0; i < 128; i++)
    aie::store_v(y + i * 32, z);
  float *y1 = y + TILE_LEN;
  for (int r = 0; r < QROWS; r++)
    aie::store_v(y1 + r * 64, z);
}

} // namespace

/// One time, before the loop of the core: the ping-pong words.
extern "C" void vision_attn_row_init(int32_t *__restrict pp) {
  for (int i = 0; i < PP_LEN; i++)
    pp[i] = 0;
}

/// One unit. q0 / q1 are the ping-pong buffers of the q DMA (pp holds the next one). The int32 arguments are the
/// lock values.
extern "C" void vision_attn_row_unit(bf16 *__restrict q0, bf16 *__restrict q1, float *__restrict y,
                                     bf16 *__restrict p, bf16 *__restrict o, int32_t *pp, int32_t q_prod,
                                     int32_t q_cons, int32_t o_prod, int32_t o_cons) {
  // Round to nearest even in each fp32 -> bf16 conversion, as the host does.
  aie::set_rounding(aie::rounding_mode::conv_even);

  // 1. The q of the unit, [QK_STEPS][QROWS][32]: each row has BIAS0 and - (its score of key 0) in the bias word (host);
  // row 0 of the last step has the block count and the valid flag.
  const int qi = pp[PP_IDX_Q];
  pp[PP_IDX_Q] = qi ^ 1;
  bf16 *q = qi ? q1 : q0;
  lock_wait(q, q_cons);
  trace_sync0();
  const int blocks = ((const uint16_t *)q)[Q_IDX_BLOCKS];
  const int valid = ((const uint16_t *)q)[Q_IDX_VALID];

  if (!valid) { // no q row < S: take the images off the stream (2 + 2 pairs reads of 128 B), out = 0
    attn_hdr((int32_t *)p, PORT, blocks * (BLOCK_WORDS / 64) - 1);
    release(q, q_prod, 1);
    lock_wait(o, o_prod);
    zero_out(o);
    release(o, o_cons, 1);
    trace_sync1();
    return;
  }

  // 2. The passes of 2 .. PASS key blocks (attn_mm needs 4 steps): PASS blocks; PASS + 1 left: PASS - 1, then 2
  // (as pass_blocks in host/vision_attn_seq.hpp). `blocks` is 2 or more.
  zero_y(y);
  const float c = SCORE_SCALE;
  alignas(aie::vector_decl_align) uint32_t lm[32];  // from attn_s / attn_merge: lane L_LANE = the largest l of the unit
  for (int b0 = 0, nb; b0 < blocks; b0 += nb) {
    const int rem = blocks - b0;
    nb = rem == PASS + 1 ? PASS - 1 : rem < PASS ? rem : PASS;
#if defined(VISION_ATTN_FAST_3_2) && VISION_ATTN_FAST_3_2
    attn_qk_expn_pass(q, PORT, p, p + HALF_LEN, c, nb);
    attn_pv_2tile(p, PORT, y, y + TILE_LEN, lm, 2 * nb, 1);
#else
    for (int b = 0; b < nb; b++) {
      bf16 *pb = p + b * 2 * HALF_LEN;
      attn_mm(q, PORT, QK_STEPS, 1);
      attn_expn(pb, nullptr, nullptr, pb + HALF_LEN, c);
    }
    for (int t = 0; t < TILES; t++) {
      if (t == TILES - 1)
        attn_mm_half(p, PORT, 2 * nb, 1);
      else
        attn_mm(p, PORT, 2 * nb, 1);
      float *yt = y + t * TILE_LEN;
      if (b0 > 0)
        attn_merge(yt, lm, yt);
      else
        attn_s(yt, lm, 1.0f);
    }
#endif
    // more passes come: a row with a large sum gets a smaller scale (l is positive: its bits order as integers)
    if (b0 + nb < blocks && lm[L_LANE] > __builtin_bit_cast(uint32_t, L_LIMIT))
      rescale((uint32_t *)y, (uint32_t *)q);
  }
  release(q, q_prod, 1);

  // 3. out = y / l.
  lock_wait(o, o_prod);
  finalize(y, o);
  release(o, o_cons, 1);
  trace_sync1();
}
