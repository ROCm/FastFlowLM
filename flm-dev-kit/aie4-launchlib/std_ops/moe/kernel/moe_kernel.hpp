//===- moe_kernel.hpp - One core of moe and moe_norm ------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Core (col, row) of the MoE of `rows` token rows, one row after the other.
// One call a launch; rtp[RTP_IDX_ROWS] has the row count. moe/iron/
// moe_design.py has the floorplan and the numbers (<program>_params.hpp).
//
// NORM (moe_norm): x = rmsnorm(h + r) w first, from [h | r | w] in rw. Core
// (0, 0) sends [x | h'] before its other outputs.
//
// The weights come as full chunks into the ring w0 / w1 / w2, in round
// order: (shared column) panel `row` of the router, then for each expert of
// the column A_ROUNDS gate|up panels and DOWN_PANELS down panels. S2MM
// CT_IN brings, in order: x, (shared column) the gate of the shared expert
// and the EXPERTS logits, then the full h of each expert. MM2S CT_OUT sends,
// in order: (shared column) its LG_PIECE logits, its h piece of each
// expert, (column 0) its YP_ROWS rows of moe_out. Only the shared column
// does the router. Its top TOP_K go west on the core streams. The fp32
// partial sums of the YP_ROWS rows go from column 2 to 1 to 0 on the core
// streams.
//
// Before you include this file, include the params header of the program and
// set the alias: namespace params = <program>;
//
//===----------------------------------------------------------------------===//

#pragma once

#include "q4k_l1.hpp"

namespace moe_kernel {
using namespace params;
using q4k::acc32_t;
using q4k::acc_t;
using q4k::f32x32;
using q4k::HALF;
using bf16x32 = aie::vector<bfloat16, HALF>;
using bf16x64 = aie::vector<bfloat16, PANEL_ROWS>;

inline constexpr float LOG2E = 1.4426950408889634f;
inline constexpr float LOGIT_FILL = -1e4f;  // lsel lanes after TOP_K
inline constexpr float LOGIT_OUT = 3.0e38f; // a logit that the top_k rounds took out is -LOGIT_OUT
inline constexpr float RS_SEED = 0.125f;    // the seed of 1 / sum: sum is in [1, TOP_K]
inline constexpr int RS_STEPS = 7;          // Newton steps of 1 / sum
inline constexpr int SIG_STEPS = 2;         // Newton steps of 1 / (1 + e)
inline constexpr float SIG_C0 = 24.0f / 17.0f, SIG_C1 = 8.0f / 17.0f; // the seed of 1 / d, d in [1, 2]
inline constexpr uint32_t ADDR_HI_MASK = (1u << ADDR_HI_BITS) - 1;
inline constexpr int ADDR_SHIFT = 32;
inline constexpr int STREAM_WORDS = 16; // int32 of a stream read or write
inline constexpr int HALVES = 2;     // shim BDs of a routed expert
inline constexpr int ADDR_WORDS = 2; // rtp words of a shim BD address
inline constexpr int SEND_COL = 1;      // the column that sends the top TOP_K on to column 0
inline constexpr int SUM_COLS = 2;      // columns that add a partial sum from the east

// Scratch (fp32): acc[YP_ROWS] | pan[PANEL_ROWS] | lsel[LSEL_WORDS]
inline constexpr int SCRATCH_PAN = YP_ROWS;
inline constexpr int SCRATCH_LSEL = YP_ROWS + PANEL_ROWS;
static_assert(SCRATCH_LSEL + LSEL_WORDS == SCRATCH_WORDS, "the scratch layout");
static_assert(LSEL_WORDS == HALF && MSG_WORDS == STREAM_WORDS, "one vector of lsel, one stream word of msg");

/// The w ring. i (the buffer of the next chunk) is in pp[PP_IDX_W] between
/// launches: the chunks of a row are not a multiple of W_BUFS.
struct Ring {
  uint8_t *buf[W_BUFS];
  int i;
  int32_t prod, cons;
};

/// The x part of the chunks of the two vectors a core multiplies: x (A_CHUNKS chunks: the router and the gate|up
/// panels) and the h of an expert (B_CHUNKS chunks: the down panels). Made one time for each vector, not for
/// each panel (static: not on the 4 KiB stack).
static q4k::XChunk xc_x[A_CHUNKS], xc_h[B_CHUNKS];

/// pan = the next n chunks of the ring against x[CHUNK_K n]; xc[c] = x_chunk(x + CHUNK_K c). One copy of the
/// chunk code for all panels (the program memory is small).
static __attribute__((noinline)) void panel(Ring &w, const bfloat16 *x, const q4k::XChunk *xc, int n,
                                            const bfloat16 *pick, float *pan) {
  acc_t y = aie::zeros<accfloat, PANEL_ROWS>();
#pragma clang loop min_iteration_count(1)
  for (int c = 0; c < n; ++c) {
    uint8_t *b = w.buf[w.i];
    w.i = w.i + 1 == W_BUFS ? 0 : w.i + 1;
    acquire_greater_equal(b, w.cons, 1);
    q4k::chunk(y, b, x + c * CHUNK_K, xc[c], pick);
    release(b, w.prod, 1);
  }
  aie::store_v(pan, y.to_vector<float>());
}

/// sigmoid(g) = r or e r, with e = 2^(-|g| log2 e) and r = 1 / (1 + e) by
/// SIG_STEPS Newton steps.
static inline __attribute__((always_inline)) f32x32 sigmoid32(f32x32 gf) {
  const f32x32 two = aie::broadcast<float, HALF>(2.0f);
  const f32x32 c0 = aie::broadcast<float, HALF>(SIG_C0);
  const f32x32 e = aie::exp2<float>(aie::mul(aie::abs(gf), -LOG2E).to_vector<float>());
  const f32x32 d = aie::add(e, 1.0f);
  acc32_t ra(c0);
  f32x32 rv = aie::msc(ra, d, SIG_C1).to_vector<float>();
#pragma unroll
  for (int it = 0; it < SIG_STEPS; it++) {
    acc32_t t(two);
    rv = aie::mul(rv, aie::msc(t, d, rv).to_vector<float>()).to_vector<float>();
  }
  const f32x32 er = aie::mul(e, rv).to_vector<float>();
  return aie::select(rv, er, aie::lt(gf, 0.0f));
}

/// o = [bf16(h' w s) | h'], h' = bf16(x + r), s = 1 / rms(h'): the arithmetic
/// of rms_add, bit for bit.
static __attribute__((noinline)) void add_norm(bfloat16 *restrict o, const bfloat16 *restrict x,
                                               const bfloat16 *restrict r, const bfloat16 *restrict w) {
  constexpr int STEP = 2 * HALF;
  bfloat16 *restrict h = o + D;
  acc32_t s0 = aie::zeros<accfloat, HALF>(), s1 = aie::zeros<accfloat, HALF>();
#pragma clang loop min_iteration_count(D / STEP)
  for (int i = 0; i < D; i += STEP) {
    acc32_t a0, a1;
    a0.from_vector(aie::load_v<HALF>(x + i));
    a1.from_vector(aie::load_v<HALF>(x + i + HALF));
    a0 = aie::add(a0, aie::load_v<HALF>(r + i));
    a1 = aie::add(a1, aie::load_v<HALF>(r + i + HALF));
    const bf16x32 h0 = a0.to_vector<bfloat16>(), h1 = a1.to_vector<bfloat16>();
    aie::store_v(h + i, h0);
    aie::store_v(h + i + HALF, h1);
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
  }
  const float s =
      aie::invsqrt(aie::reduce_add(aie::add(s0.to_vector<float>(), s1.to_vector<float>())) * (1.0f / D) + EPS);
  const bfloat16 *restrict hr = o + D;
#pragma clang loop min_iteration_count(D / STEP)
  for (int i = 0; i < D; i += STEP) {
    const f32x32 p0 = aie::mul(aie::load_v<HALF>(hr + i), aie::load_v<HALF>(w + i)).to_vector<float>();
    const f32x32 p1 = aie::mul(aie::load_v<HALF>(hr + i + HALF), aie::load_v<HALF>(w + i + HALF)).to_vector<float>();
    aie::store_v(o + i, aie::mul(p0, s).to_vector<bfloat16>());
    aie::store_v(o + i + HALF, aie::mul(p1, s).to_vector<bfloat16>());
  }
}

/// The top TOP_K of logits lg[0 .. EXPERTS) (ties: the lower index; padded router rows past EXPERTS never) and their
/// softmax, as bf16 values in fp32. lsel: LSEL_WORDS fp32 of scratch; lg[top[k]] is overwritten in place.
static __attribute__((noinline)) void top_k(float *restrict lg, float *restrict lsel, int *restrict top,
                                            float *restrict wsel) {
  static_assert(EXPERTS % HALF == 0 && HALF == 32, "the logits are whole 32-lane vectors");
  constexpr int VECS = EXPERTS / HALF;
  aie::store_v(lsel, aie::broadcast<float, HALF>(LOGIT_FILL));
  float key0 = 0.0f;
  for (int k = 0; k < TOP_K; ++k) {
    f32x32 mx = aie::load_v<HALF>(lg);
#pragma unroll
    for (int i = 1; i < VECS; ++i)
      mx = aie::max(mx, aie::load_v<HALF>(lg + HALF * i));
    const float m = aie::reduce_max(mx);
    const f32x32 mv = aie::broadcast<float, HALF>(m);
    uint32_t masks[VECS];
#pragma unroll
    for (int i = 0; i < VECS; ++i)
      masks[i] = aie::ge(aie::load_v<HALF>(lg + HALF * i), mv).to_uint32();
    int idx = 0;
    for (int i = 0; i < VECS; ++i)
      if (masks[i]) {
        idx = HALF * i + __builtin_ctz(masks[i]);
        break;
      }
    lg[idx] = -LOGIT_OUT;
    if (k == 0)
      key0 = m;
    lsel[k] = m;
    top[k] = idx;
  }
  const f32x32 l = aie::load_v<HALF>(lsel);
  const f32x32 e = aie::exp2<float>(aie::mul(aie::sub(l, key0), LOG2E).to_vector<float>());
  const f32x32 s = aie::broadcast<float, HALF>(aie::reduce_add(e));
  const f32x32 two = aie::broadcast<float, HALF>(2.0f);
  f32x32 rs = aie::broadcast<float, HALF>(RS_SEED);
  for (int it = 0; it < RS_STEPS; ++it) {
    acc32_t tt(two);
    rs = aie::mul(rs, aie::msc(tt, s, rs).to_vector<float>()).to_vector<float>();
  }
  acc32_t wa;
  wa.from_vector(aie::mul(e, rs).to_vector<float>());
  const bf16x32 wts = wa.to_vector<bfloat16>();
  for (int k = 0; k < TOP_K; ++k)
    wsel[k] = (float)(bfloat16)wts[k];
}

union Word {
  float f;
  uint32_t u;
};

} // namespace moe_kernel

/// pp[0 .. n) = 0. The core calls it one time, before its loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The picker matrix of q4k::chunk. The core calls it one time.
extern "C" void make_pick(bfloat16 *pick) { q4k::make_pick(pick); }

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One launch of core (col, row). The last nine arguments are lock values.
extern "C" void moe_core(uint8_t *restrict w0, uint8_t *restrict w1, uint8_t *restrict w2, bfloat16 *restrict xg,
                         float *restrict lg, bfloat16 *restrict h, float *restrict lgo, bfloat16 *restrict hp,
                         bfloat16 *restrict yo, int32_t *rtp, const bfloat16 *restrict pick,
                         float *restrict scratch, bfloat16 *restrict rw, int32_t *restrict pp, int32_t col,
                         int32_t row, int32_t w_prod, int32_t w_cons, int32_t lk_in, int32_t lk_out,
                         int32_t lk_base, int32_t lk_addr, int32_t in_free, int32_t done, int32_t lk_rows) {
  using namespace params;
  using namespace moe_kernel;
  trace_sync0(); // trace sync points (make trace): the start and the end of the launch
  const aie::rounding_mode rm = aie::get_rounding();
  aie::set_rounding(aie::rounding_mode::conv_even);
  float *const acc = scratch;
  float *const pan = scratch + SCRATCH_PAN;
  float *const lsel = scratch + SCRATCH_LSEL;
  volatile int32_t *const rv = rtp; // the host and the core read and write it
  static_assert(2 * HP_WORDS == A_ROUNDS * HALF, "one h piece of an expert");
  Ring w = {{w0, w1, w2}, pp[PP_IDX_W], w_prod, w_cons};
  const bool shared = col == SHARED_COL;
  // moe_norm: core (0, 0) also sends [x | h'] first
  const bool send_xh = NORM && col == 0 && row == 0;
  // The S2MM CT_IN and MM2S CT_OUT BDs of a row (the shared column also gets
  // the gate and the logits, and sends its logits)
  const int n_in = (shared ? 3 : 1) + COL_EXPERTS;
  const int n_out = (shared ? 1 : 0) + (col == 0 ? 1 : 0) + COL_EXPERTS + (send_xh ? 1 : 0);
  // xg: [x | g] (moe), [x | h' | g] (moe_norm)
  const bfloat16 *gate = xg + (NORM ? 2 : 1) * D;
  // The first slot of the column (the shared column: its expert 0 is the shared one)
  const int first_slot = shared ? COL_EXPERTS * SHARED_COL - 1 : COL_EXPERTS * col;
  static_assert((uint64_t)EXPERTS * EXPERT_BYTES < (1ull << 32), "expert bank fits in 32-bit offset");
  uint32_t hi = 0, start_lo = 0;
  int rows = 1;
#pragma clang loop min_iteration_count(1)
  for (int t = 0; t < rows; ++t) {
    // x: from the stream (moe), or rmsnorm(h + r) w from rw = [h | r | w] (moe_norm)
    acquire_greater_equal(NORM ? rw : xg, lk_in, 1);
    if (NORM) {
      add_norm(xg, rw, rw + D, rw + 2 * D);
      if (send_xh)
        release(xg, lk_out, 1);
    }
    // The x part of the chunks of x: one time for the row (the router, the gate|up panels). The core waits
    // for the router data, or for the top TOP_K, anyway.
    static_assert(ROUTER_CHUNKS / ROWS == A_CHUNKS && SLICE_CHUNKS == A_CHUNKS, "xc_x: one x of A_CHUNKS chunks");
    for (int c = 0; c < A_CHUNKS; ++c)
      xc_x[c] = q4k::x_chunk(xg + c * CHUNK_K);
    // The router (shared column): the logits LG_PIECE row .. of its gate,
    // then all EXPERTS back, the top TOP_K and their softmax. The top TOP_K
    // (ids, then bf16 weights as fp32) go west on the core streams before
    // the partial sums. Column SEND_COL sends them on.
    int top[TOP_K];
    float wsel[TOP_K];
    uint32_t *msg = (uint32_t *)lsel;
    if (shared) {
      panel(w, xg, xc_x, ROUTER_CHUNKS / ROWS, pick, pan);
      aie::store_v(lgo, aie::load_v<LG_PIECE>(pan));
      release(lgo, lk_out, 1);

      // lk_in counts the S2MM CT_IN BDs in their order: x, the gate, the logits. The gate is not needed yet.
      acquire_greater_equal(xg, lk_in, 1);
      acquire_greater_equal(lg, lk_in, 1);
      top_k(lg, lsel, top, wsel);
      for (int k = 0; k < TOP_K; ++k) {
        Word v;
        v.f = wsel[k];
        msg[k] = top[k];
        msg[TOP_K + k] = v.u;
      }
      put_ms(v16int32(aie::load_v<MSG_WORDS>((const int32_t *)msg)), 0);
    } else {
      aie::store_v((uint8_t *)msg, aie::vector<uint8_t, 4 * MSG_WORDS>(get_ss_v64uint8(CORE_STREAM)));
      if (col == SEND_COL)
        put_ms(v16int32(aie::load_v<MSG_WORDS>((const int32_t *)msg)), 0);
      for (int k = 0; k < TOP_K; ++k) {
        Word v;
        v.u = msg[TOP_K + k];
        top[k] = msg[k];
        wsel[k] = v.f;
      }
    }

    // Row 0 points the two shim BDs (one for each half) of each routed
    // expert of the column: BD words 0, 1 (the high address under the top
    // bits of word 0, the low address) from the start of the experts. The
    // host writes the start one time (rtp RTP_IDX_START: low, then high).
    if (row == 0) {
      if (t == 0) {
        acquire_greater_equal(rtp, lk_base, 1);
        start_lo = (uint32_t)rv[RTP_IDX_START];
        hi = (uint32_t)rv[RTP_IDX_START + 1];
      }
      const uint32_t hi_base = hi & ADDR_HI_MASK, hi_keep = hi & ~ADDR_HI_MASK;
      for (int x = shared ? 1 : 0, k = 0; x < COL_EXPERTS; ++x, ++k) {
        const uint32_t exp_off = (uint32_t)top[first_slot + x] * (uint32_t)EXPERT_BYTES;
        for (int half = 0; half < HALVES; ++half) {
          const uint32_t lo = start_lo + exp_off + (uint32_t)(half ? HALF_BYTES : 0);
          const uint32_t hi_a = (hi_base + (lo < start_lo)) & ADDR_HI_MASK;
          const int at = RTP_IDX_BD + ADDR_WORDS * (HALVES * k + half);
          rv[at] = (int32_t)(hi_keep | hi_a);
          rv[at + 1] = (int32_t)lo;
        }
      }
      release(rtp, lk_addr, 1);
    }

    // The scale of the shared expert: bf16(sigmoid(gate . x))
    bfloat16 sh_scale = (bfloat16)1.0f;
    if (shared) {
      acc32_t za = aie::zeros<accfloat, HALF>();
      for (int i = 0; i < D; i += HALF)
        za = aie::mac(za, aie::load_v<HALF>(xg + i), aie::load_v<HALF>(gate + i));
      acc32_t sa;
      sa.from_vector(sigmoid32(aie::broadcast<float, HALF>(aie::reduce_add(za.to_vector<float>()))));
      sh_scale = sa.to_vector<bfloat16>()[0];
    }

    for (int i = 0; i < YP_ROWS; i += PANEL_ROWS)
      aie::store_v(acc + i, aie::zeros<float, PANEL_ROWS>());
    for (int x = 0; x < COL_EXPERTS; ++x) {
      const bool is_shared = shared && x == 0;
      const bfloat16 coef = is_shared ? (bfloat16)1.0f : (bfloat16)wsel[first_slot + x];
      // gate|up panel ROWS j + row: hpe[HALF j ..] = bf16(bf16(silu(g)) u)
      bfloat16 *hpe = hp + x * A_ROUNDS * HALF;
      for (int j = 0; j < A_ROUNDS; ++j) {
        panel(w, xg, xc_x, SLICE_CHUNKS, pick, pan);
        acc_t y;
        y.from_vector(aie::load_v<PANEL_ROWS>(pan));
        const bf16x64 gu = y.to_vector<bfloat16>();
        acc32_t ga;
        ga.from_vector(gu.extract<HALF>(0));
        const f32x32 gf = ga.to_vector<float>();
        const bf16x32 sg = aie::mul(gf, sigmoid32(gf)).to_vector<bfloat16>();
        aie::store_v(hpe + HALF * j, aie::mul(sg, gu.extract<HALF>(1)).to_vector<bfloat16>());
      }
      release(hp, lk_out, 1);
      // The full h, then the down panels of the core into acc
      acquire_greater_equal(h, lk_in, 1);
      const bfloat16 *he = h + x * INTER;
      for (int c = 0; c < B_CHUNKS; ++c)
        xc_h[c] = q4k::x_chunk(he + c * CHUNK_K);
      for (int p = 0; p < DOWN_PANELS; ++p) {
        panel(w, he, xc_h, B_CHUNKS, pick, pan);
        acc_t y;
        y.from_vector(aie::load_v<PANEL_ROWS>(pan));
        bf16x64 d = y.to_vector<bfloat16>();
        if (is_shared)
          d = aie::mul(d, sh_scale).to_vector<bfloat16>();
        acc_t a;
        a.from_vector(aie::load_v<PANEL_ROWS>(acc + PANEL_ROWS * p));
        a = aie::mac(a, d, coef);
        aie::store_v(acc + PANEL_ROWS * p, a.to_vector<float>());
      }
    }

    // The partial of column 2 -> column 1 (adds) -> column 0 (adds, writes moe_out)
    if (col < SUM_COLS)
      for (int i = 0; i < YP_ROWS; i += STREAM_WORDS) {
        const aie::vector<float, STREAM_WORDS> v =
            aie::vector<uint8_t, 4 * STREAM_WORDS>(get_ss_v64uint8(CORE_STREAM)).cast_to<float>();
        aie::store_v(acc + i, aie::add(aie::load_v<STREAM_WORDS>(acc + i), v));
      }
    if (col > 0) {
      for (int i = 0; i < YP_ROWS; i += STREAM_WORDS)
        put_ms(v16int32(aie::load_v<STREAM_WORDS>(acc + i).cast_to<int32_t>()), i + STREAM_WORDS == YP_ROWS ? 1 : 0);
    } else {
      for (int i = 0; i < YP_ROWS; i += PANEL_ROWS) {
        acc_t a;
        a.from_vector(aie::load_v<PANEL_ROWS>(acc + i));
        aie::store_v(yo + i, a.to_vector<bfloat16>());
      }
      release(yo, lk_out, 1);
    }
    // The inputs of the row are free and its outputs are sent. The row count
    // is in now.
    release(xg, in_free, n_in);
    acquire_greater_equal(hp, done, n_out);
    if (t == 0) {
      acquire_greater_equal(rtp, lk_rows, 1);
      rows = rv[RTP_IDX_ROWS];
    }
  }
  pp[PP_IDX_W] = w.i;
  aie::set_rounding(rm);
  trace_sync1();
}
