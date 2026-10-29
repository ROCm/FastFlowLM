//===- dqmm.cc - Q4_K dequant + MMAC bf16 matmul, one panel a call -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// the development tree FLM_Xclbin_AIE4/qwen3_6_moe/dequant_mm's kernel, unchanged
// but for the design header. One call is one panel: y[64 x 64] = x[64 x K]
// W[64 x K]^T. Per K chunk: dequantize the chunk once into W[kb][n][k] (8
// matrix-register images, k fastest), multiply it into both 32-row M tiles
// (fp32 partial sums wait in L1); the last chunk writes bf16 y (or, DQ_GLU,
// h = bf16(bf16(silu(g)) u)). DQ_BF16W: the chunk is W already.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "dqmm_design.h"

#define Q4_GROUP DQ_Q4_GROUP
#define Q4_GROUPS DQ_Q4_GROUPS

typedef bfloat16 bf16;

extern "C" {
void dequant_mm_panel(bf16 *restrict x0, bf16 *restrict x1,
                      uint8 *restrict q0, uint8 *restrict q1,
                      bf16 *restrict y0, bf16 *restrict y1,
                      bf16 *restrict W, float *restrict acc_l1,
                      uint8 *restrict scale_l1, bf16 *restrict pick);
}


// bf16 has an 8 bit mantissa, so on [128, 256) its ulp is exactly 1 and the
// bit pattern 0x4300 | q *is* 128 + q for every nibble q.  Unpack the nibbles
// to bytes and zip 0x43 in as the high byte: a uint4 -> bf16 conversion with
// no arithmetic.  The 128 is paid back in the per-row offset.
static constexpr uint8 Q4_BIASED_EXP_BYTE = 0x43;
static constexpr float NIBBLE_BIAS = 128.0f;

/// pick[t] = e_t 2^120 (row t of 32 x 32, a design buffer: a static table
/// would be rewritten with the DM image on every launch).  An MMAC of the
/// staged s | m words against it gives value t of rows 0..31 (t < 16) or of
/// rows 32..63 (16 + t) in lanes 0..31, times 2^-13 -- exact, as a staged
/// byte v is the bf16 v 2^-133.
static bool pick_ready = false;

static inline __attribute__((always_inline)) aie::vector<float, 32>
picked(const bf16 *a) {
  aie::accum<accfloat, 64> p(mac_conf(*(const v32bfloat16 *)a,
                                      undef_v64accfloat(), true));
  return p.to_vector<float>().extract<32>(0);
}

// 32 bf16 times 2^13, as fp32 (exact): picked() values are v 2^-13.
static inline __attribute__((always_inline)) aie::vector<float, 32>
times_2_13(const bf16 *p) {
  aie::accum<accfloat, 32> a;
  a.from_vector(aie::load_v<32>(p));
  return aie::mul(a.to_vector<float>(), 8192.0f).to_vector<float>();
}

/// Every (group, row) of the chunk: a = bf16(S s_g), c = bf16(M m_g), and the
/// offset the biased nibble needs, c - 128 a, kept in fp32 (exact: both are
/// bf16 and 128 is a power of two).  Stored in the order dequant_chunk walks
/// rows: per group, rows 2v, 2v + 1, 2v + 32, 2v + 33 for v = 0..15.
static inline __attribute__((always_inline)) void
chunk_scales(const uint8 *restrict qw, bf16 *restrict a_s,
             float *restrict c_s, bf16 *restrict pick) {
  if (!pick_ready) {
    for (int t = 0; t < 32; t++)
      for (int i = 0; i < 32; i++)
        pick[32 * t + i] = i == t ? bf16(0x1p120f) : bf16(0.0f);
    pick_ready = true;
  }
#pragma unroll
  for (int r = 0; r < 16; r++)
    insert_staging(
        v64bfloat16(to_v64uint16(*(const v64uint8 *)(qw + 64 * r))), r);
  staging_to_matrix_m32x64bfloat16();

  const bf16 *pS = (const bf16 *)(qw + DQ_CHUNK_S_OFF);
  const bf16 *pM = (const bf16 *)(qw + DQ_CHUNK_M_OFF);
  const aie::vector<float, 32> S13[2] = {times_2_13(pS), times_2_13(pS + 32)};
  const aie::vector<float, 32> M13[2] = {times_2_13(pM), times_2_13(pM + 32)};
#pragma unroll
  for (int g = 0; g < Q4_GROUPS; g++) {
    aie::vector<bf16, 32> a[2];
    aie::vector<float, 32> off[2];
#pragma unroll
    for (int h = 0; h < 2; h++) { // rows 0..31, 32..63
      // s S and m M are exact in fp32 (8 x 8 bits); one rounding to bf16
      a[h] = aie::mul(picked(pick + 32 * (16 * h + g)), S13[h]).to_vector<bf16>();
      aie::vector<bf16, 32> c =
          aie::mul(picked(pick + 32 * (16 * h + 8 + g)), M13[h]).to_vector<bf16>();
      aie::accum<accfloat, 32> o;
      o.from_vector(c);
      off[h] = aie::msc(o, a[h], bf16(NIBBLE_BIAS)).to_vector<float>();
    }
    const auto az = aie::interleave_zip(a[0], a[1], 2);
    const auto oz = aie::interleave_zip(off[0], off[1], 2);
    aie::store_v(a_s + g * DQ_N, az.first);
    aie::store_v(a_s + g * DQ_N + 32, az.second);
    aie::store_v(c_s + g * DQ_N, oz.first);
    aie::store_v(c_s + g * DQ_N + 32, oz.second);
  }
}

/// The chunk in qw -> W[g][n][k], 8 x 64 rows of 32 k.
static void dequant_chunk(bf16 *restrict W, const uint8 *restrict qw,
                          uint8 *restrict scale_l1, bf16 *restrict pick) {
  bf16 *a_s = (bf16 *)scale_l1;
  float *c_s = (float *)(scale_l1 + Q4_GROUPS * DQ_N * 2);
  chunk_scales(qw, a_s, c_s, pick);

  const uint8 *qs = qw + DQ_CHUNK_QS_OFF;
  const bf16 *pa = a_s;
  const float *pc = c_s;
  const aie::vector<uint8, 64> bias =
      aie::broadcast<uint8, 64>(Q4_BIASED_EXP_BYTE);
  for (int g = 0; g < Q4_GROUPS; g++) {
    // Word v: rows 2v, 2v + 1 in the low nibbles, 2v + 32, 2v + 33 high.
    bf16 *wl = W + g * DQ_N * DQ_K_INNER;
    bf16 *wh = wl + 32 * DQ_K_INNER;
    for (int v = 0; v < 16; v++)
      chess_prepare_for_pipelining chess_loop_range(16, 16) {
        aie::vector<uint4, 128> q = aie::load_v<128>((const uint4 *)qs);
        qs += 64;
        aie::vector<uint8, 128> qb = aie::unpack(q);
        auto lh =
            aie::interleave_unzip(qb.extract<64>(0), qb.extract<64>(1), 1);
        auto zl = aie::interleave_zip(lh.first, bias, 1);
        auto zh = aie::interleave_zip(lh.second, bias, 1);
        const aie::vector<bf16, 32> x[4] = {aie::vector_cast<bf16>(zl.first),
                                            aie::vector_cast<bf16>(zl.second),
                                            aie::vector_cast<bf16>(zh.first),
                                            aie::vector_cast<bf16>(zh.second)};
        bf16 *dst[4] = {wl, wl + DQ_K_INNER, wh, wh + DQ_K_INNER};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          // w = (128 + q) a + (c - 128 a)
          aie::accum<accfloat, 32> acc(aie::broadcast<float, 32>(pc[j]));
          acc = aie::mac(acc, x[j], pa[j]);
          aie::store_v(dst[j], acc.to_vector<bf16>());
        }
        pa += 4;
        pc += 4;
        wl += 2 * DQ_K_INNER;
        wh += 2 * DQ_K_INNER;
      }
  }
}

#if DQ_GLU
/// One M tile's panel from the partial sums in L1, g | u per row ->
/// h = bf16(bf16(silu(g)) u), 32 wide.  sigmoid(g) = r or e r, with
/// e = 2^(-|g| log2 e) (VEXP2) and r = 1 / (1 + e) by two Newton steps from a
/// linear guess -- moe_expert's glu_panel: there is no native vector
/// reciprocal, and tanh(g/2) cancels for g < 0.
static void glu_tile(const v64accfloat *restrict acc, bf16 *restrict y) {
  const aie::vector<float, 32> two = aie::broadcast<float, 32>(2.0f);
  const aie::vector<float, 32> c0 = aie::broadcast<float, 32>(24.0f / 17.0f);
  for (int r = 0; r < DQ_M; r++)
    chess_prepare_for_pipelining {
      aie::vector<bf16, 64> gu =
          aie::accum<accfloat, 64>(acc[r]).to_vector<bf16>();
      aie::vector<bf16, 32> g = gu.extract<32>(0);
      aie::vector<bf16, 32> u = gu.extract<32>(1);
      aie::accum<accfloat, 32> ga;
      ga.from_vector(g);
      aie::vector<float, 32> gf = ga.to_vector<float>();
      aie::vector<float, 32> e = aie::exp2<float>(
          aie::mul(aie::abs(gf), -1.4426950408889634f).to_vector<float>());
      aie::vector<float, 32> d = aie::add(e, 1.0f); // [1, 2]
      // 1/d on [1, 2]: 24/17 - 8/17 d is within 1/17, each step squares it.
      aie::accum<accfloat, 32> ra(c0);
      aie::vector<float, 32> rv =
          aie::msc(ra, d, 8.0f / 17.0f).to_vector<float>();
#pragma unroll
      for (int it = 0; it < 2; it++) {
        aie::accum<accfloat, 32> t(two);
        aie::vector<float, 32> tv = aie::msc(t, d, rv).to_vector<float>();
        rv = aie::mul(rv, tv).to_vector<float>();
      }
      aie::vector<float, 32> er = aie::mul(e, rv).to_vector<float>();
      aie::vector<float, 32> sig = aie::select(rv, er, aie::lt(gf, 0.0f));
      aie::vector<bf16, 32> s = aie::mul(gf, sig).to_vector<bf16>();
      aie::store_v(y + r * DQ_N_OUT, aie::mul(s, u).to_vector<bf16>());
    }
}
#endif

/// One M tile against the dequantized chunk: acc += x[32 x 256] W^T.
static inline __attribute__((always_inline)) void
mm_chunk(v64accfloat *acc, const bf16 *restrict x, bf16 *restrict W,
         bool first) {
  int zero_acc = first;
  for (int kb = 0; kb < DQ_KB; kb++)
    chess_prepare_for_pipelining {
      load_staging((v64bfloat16 *)(W + kb * DQ_N * DQ_K_INNER));
      staging_to_matrix_m32x64bfloat16();
      const bf16 *xr = x + kb * DQ_K_INNER;
#pragma unroll
      for (int r = 0; r < DQ_M; r++)
        acc[r] = mac_conf(*(const v32bfloat16 *)(xr + r * DQ_K_CHUNK), acc[r],
                          zero_acc);
      zero_acc = 0;
    }
}

void dequant_mm_panel(bf16 *restrict x0, bf16 *restrict x1,
                      uint8 *restrict q0, uint8 *restrict q1,
                      bf16 *restrict y0, bf16 *restrict y1,
                      bf16 *restrict W, float *restrict acc_l1,
                      uint8 *restrict scale_l1, bf16 *restrict pick) {
  // Round to nearest even in every fp32 -> bf16 narrowing; the host's
  // reference does the same.
  aie::set_rounding(aie::rounding_mode::conv_even);

  // y ping-pongs per M tile across calls: with one M tile a panel, the
  // core's DMA alternates buffers from panel to panel.
  static unsigned y_turn = 0;

  for (int kc = 0; kc < DQ_K_CHUNKS; kc++) {
    // The lock calls are the fenced (id, value) forms: with the pointer form
    // chess may hoist a load of the buffer above its acquire
    // (gated_deltanet_bf16 hung on exactly that).
    // qw ping-pongs per chunk, and a panel is an even number of chunks.
    uint8 *qw = (kc & 1) ? q1 : q0;
    acquire_greater_equal(DQ_LOCK_Q_CONS, 1);
#if DQ_BF16W
    // the chunk is W already; its buffer goes back after the last M tile
    bf16 *Wc = (bf16 *)qw;
#else
    bf16 *Wc = W;
    dequant_chunk(W, qw, scale_l1, pick);
    release(DQ_LOCK_Q_PROD, 1);
#endif

    for (int mt = 0; mt < DQ_M_TILES; mt++) {
      // x ping-pongs per M tile; a panel's DQ_K_CHUNKS x DQ_M_TILES is even.
      bf16 *x = ((kc * DQ_M_TILES + mt) & 1) ? x1 : x0;
      v64accfloat *pacc = (v64accfloat *)(acc_l1 + mt * DQ_M * DQ_N);
      v64accfloat acc[DQ_M];
      if (kc != 0) {
#pragma unroll
        for (int r = 0; r < DQ_M; r++)
          acc[r] = pacc[r];
      } else {
#pragma unroll
        for (int r = 0; r < DQ_M; r++)
          acc[r] = undef_v64accfloat();
      }

      acquire_greater_equal(DQ_LOCK_X_CONS, 1);
      mm_chunk(acc, x, Wc, kc == 0);
      release(DQ_LOCK_X_PROD, 1);

      if (kc != DQ_K_CHUNKS - 1) {
#pragma unroll
        for (int r = 0; r < DQ_M; r++)
          pacc[r] = acc[r];
      } else {
        bf16 *y = (y_turn++ & 1) ? y1 : y0;
        acquire_greater_equal(DQ_LOCK_Y_PROD, 1);
#if DQ_GLU
        // Through L1: the 32 accumulators handed over by pointer would go
        // to the 4 KB stack.
#pragma unroll
        for (int r = 0; r < DQ_M; r++)
          pacc[r] = acc[r];
        glu_tile(pacc, y);
#else
#pragma unroll
        for (int r = 0; r < DQ_M; r++)
          aie::store_v(y + r * DQ_N,
                       aie::accum<accfloat, 64>(acc[r]).to_vector<bf16>());
#endif
        release(DQ_LOCK_Y_CONS, 1);
      }
    }
#if DQ_BF16W
    release(DQ_LOCK_Q_PROD, 1);
#endif
  }
}
