//===- mm_glu.cc - the kernel of the image mm_glu of the op mm (GLU epilogue, steps from RTP word 1) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = act(gate) up. A panel of W is N_TILE / 2 gate rows over N_TILE / 2 up rows (the layout of mm_xr_glu). A tile is one
// call of the asm leaf kernel/asm/mm_xr_tiles.s with tiles = 1: it writes the bf16 tile [row][gate | up] into the L1 buffer gu
// (its lock pair is one private lock: it takes 1 and gives 1). Then the epilogue writes h = bf16(bf16(act(gate)) up) into the
// y slot (N_OUT = N_TILE / 2 wide). The activation is the RTP field (run time): ACT_NONE h = bf16(gate up), ACT_SILU (the
// sigmoid of mm_xr_glu.cc, the same bits), ACT_GELU (the polynomial of mm.cc). K (the MMAC steps), the tiles of a y group and the
// groups come from the RTP words, as in mm.cc.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "mm_glu_params.hpp"

typedef bfloat16 bf16;
using namespace mm_glu;

extern "C" void mm_xr_tiles(bf16 *y_now, bf16 *y_next, int steps, int tiles, int lock_prod, int lock_cons);

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

// The sigmoid: e = 2^(-|g| log2 e), r = 1 / (1 + e) by two Newton steps from a linear guess (the code of mm_xr_glu.cc).
inline constexpr float NEG_LOG2E = -1.4426950408889634f;
inline constexpr float RCP_C0 = 24.0f / 17.0f;
inline constexpr float RCP_C1 = 8.0f / 17.0f;
inline constexpr int RCP_STEPS = 2;
// GELU, tanh form: g s(g), s - 1/2 = gc Q(gc^2), gc = g clamped to [-GELU_CLAMP, GELU_CLAMP] (the code of mm.cc).
inline constexpr float GELU_CLAMP = 4.0f;
inline constexpr int GELU_DEGREE = 7;
inline constexpr float GELU_Q[GELU_DEGREE + 1] = {3.988631964e-01f,  -6.645286828e-02f, 9.848847985e-03f,
                                                  -1.094154664e-03f, 8.651334792e-05f,  -4.507724043e-06f,
                                                  1.364966806e-07f,  -1.800606220e-09f};
inline constexpr int GLU_HALF = N_TILE / 2; // g lanes, then u lanes
inline constexpr int GLU_ROWS = 4;          // rows of a trip, stage by stage: the chain of one row is latency bound
static_assert(GLU == 1 && N_OUT == GLU_HALF && L_TILE % GLU_ROWS == 0, "the GLU image: y is N_TILE / 2 wide");

/// One tile: gu [L_TILE][g | u] bf16 -> y [L_TILE][N_OUT] = bf16(bf16(act(g)) u). silu: sigmoid(g) = r (g >= 0) or e r.
template <int ACT>
__attribute__((noinline)) static void glu_rows(const bf16 *restrict gu, bf16 *restrict y) {
  using vf = aie::vector<float, GLU_HALF>;
  using vb = aie::vector<bf16, GLU_HALF>;
  const vf two = aie::broadcast<float, GLU_HALF>(2.0f);
  const vf c0 = aie::broadcast<float, GLU_HALF>(RCP_C0);
  const vf k_neg = aie::broadcast<float, GLU_HALF>(NEG_LOG2E);
  const vf k_pos = aie::broadcast<float, GLU_HALF>(-NEG_LOG2E);
  const vf lo = aie::broadcast<float, GLU_HALF>(-GELU_CLAMP), hi = aie::broadcast<float, GLU_HALF>(GELU_CLAMP);
#pragma clang loop min_iteration_count(L_TILE / GLU_ROWS)
  for (int r0 = 0; r0 < L_TILE; r0 += GLU_ROWS) {
    vf gf[GLU_ROWS];
    vb g[GLU_ROWS], u[GLU_ROWS], s[GLU_ROWS];
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) {
      aie::vector<bf16, N_TILE> row = aie::load_v<N_TILE>(gu + (r0 + i) * N_TILE);
      g[i] = row.extract<GLU_HALF>(0);
      u[i] = row.extract<GLU_HALF>(1);
      if constexpr (ACT != ACT_NONE) {
        aie::accum<accfloat, GLU_HALF> ga;
        ga.from_vector(g[i]);
        gf[i] = ga.to_vector<float>();
      }
    }
    if constexpr (ACT == ACT_NONE) {
#pragma unroll
      for (int i = 0; i < GLU_ROWS; i++) s[i] = g[i];
    } else if constexpr (ACT == ACT_SILU) {
      vf e[GLU_ROWS], d[GLU_ROWS], rv[GLU_ROWS];
      // e = 2^(-|g| log2 e) = 2^min(-g log2 e, g log2 e) (bit-exact; aie::abs of an fp32 vector is a loop over the lanes)
#pragma unroll
      for (int i = 0; i < GLU_ROWS; i++)
        e[i] = aie::exp2<float>(aie::min(aie::mul(gf[i], k_neg).to_vector<float>(), aie::mul(gf[i], k_pos).to_vector<float>()));
#pragma unroll
      for (int i = 0; i < GLU_ROWS; i++) {
        d[i] = aie::add(e[i], 1.0f); // [1, 2]
        aie::accum<accfloat, GLU_HALF> ra(c0);
        rv[i] = aie::msc(ra, d[i], RCP_C1).to_vector<float>();
      }
#pragma unroll
      for (int it = 0; it < RCP_STEPS; it++) {
#pragma unroll
        for (int i = 0; i < GLU_ROWS; i++) {
          aie::accum<accfloat, GLU_HALF> t(two);
          vf tv = aie::msc(t, d[i], rv[i]).to_vector<float>();
          rv[i] = aie::mul(rv[i], tv).to_vector<float>();
        }
      }
#pragma unroll
      for (int i = 0; i < GLU_ROWS; i++) {
        vf er = aie::mul(e[i], rv[i]).to_vector<float>();
        vf sig = aie::select(rv[i], er, aie::lt(gf[i], 0.0f));
        s[i] = aie::mul(gf[i], sig).to_vector<bf16>();
      }
    } else {
      vf xc[GLU_ROWS], x2[GLU_ROWS], p[GLU_ROWS];
#pragma unroll
      for (int i = 0; i < GLU_ROWS; i++) {
        xc[i] = aie::min(aie::max(gf[i], lo), hi);
        x2[i] = aie::mul(xc[i], xc[i]).to_vector<float>();
        p[i] = aie::broadcast<float, GLU_HALF>(GELU_Q[GELU_DEGREE]);
      }
#pragma unroll
      for (int k = GELU_DEGREE - 1; k >= 0; k--) {
#pragma unroll
        for (int i = 0; i < GLU_ROWS; i++) {
          aie::accum<accfloat, GLU_HALF> a(aie::broadcast<float, GLU_HALF>(GELU_Q[k]));
          p[i] = aie::mac(a, x2[i], p[i]).to_vector<float>();
        }
      }
#pragma unroll
      for (int i = 0; i < GLU_ROWS; i++) {
        aie::accum<accfloat, GLU_HALF> half(aie::broadcast<float, GLU_HALF>(0.5f));
        vf sg = aie::mac(half, xc[i], p[i]).to_vector<float>();
        s[i] = aie::mul(gf[i], sg).to_vector<bf16>();
      }
    }
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) aie::store_v(y + (r0 + i) * N_OUT, aie::mul(s[i], u[i]).to_vector<bf16>());
  }
}

/// The core calls it one time: the rounding of each fp32 -> bf16 narrowing.
extern "C" void mm_glu_init() { aie::set_rounding(aie::rounding_mode::conv_even); }

/// One y group: `tiles` tiles (an even count: the y slots are back at y0 after the call) of `steps` MMAC steps.
/// lock_gu: the private lock of gu (the leaf takes it and gives it). The trace sync points (make trace) are the
/// start and the end of the group.
template <int ACT>
static void group_glu(bf16 *y0, bf16 *y1, bf16 *gu, int steps, int tiles, int lock_prod, int lock_cons, int lock_gu, int &yp) {
  trace_sync0();
  bf16 *const y[2] = {y0, y1};
  for (int t = 0; t < tiles; t++) {
    mm_xr_tiles(gu, gu, steps, 1, lock_gu, lock_gu);
    bf16 *ys = y[(yp + t) & 1];
    acquire_greater_equal(ys, lock_prod, 1);
    glu_rows<ACT>(gu, ys);
    release(ys, lock_cons, 1);
  }
  yp ^= (tiles & 1);
  trace_sync1();
}

/// One call: wait for the lock `go` (the host gave it after the RTP words), then run the y groups of the words
/// (word 0 = groups << (RTP_ACT_BITS + RTP_TILES_BITS) | tiles << RTP_ACT_BITS | act, word 1 = steps).
extern "C" void mm_call_glu(int *rtp, bf16 *y0, bf16 *y1, bf16 *gu, int lock_prod, int lock_cons, int lock_gu, int lock_go) {
  static int yp;
  acquire_greater_equal(rtp, lock_go, 1);
  const int word = ((volatile int *)rtp)[RTP_IDX_PARAMS], steps = ((volatile int *)rtp)[RTP_IDX_STEPS];
  const int act = word & ((1 << RTP_ACT_BITS) - 1), tiles = (word >> RTP_ACT_BITS) & ((1 << RTP_TILES_BITS) - 1),
            groups = word >> (RTP_ACT_BITS + RTP_TILES_BITS);
  for (int g = 0; g < groups; g++) {
    if (act == ACT_SILU)
      group_glu<ACT_SILU>(y0, y1, gu, steps, tiles, lock_prod, lock_cons, lock_gu, yp);
    else if (act == ACT_GELU)
      group_glu<ACT_GELU>(y0, y1, gu, steps, tiles, lock_prod, lock_cons, lock_gu, yp);
    else
      group_glu<ACT_NONE>(y0, y1, gu, steps, tiles, lock_prod, lock_cons, lock_gu, yp);
  }
}
