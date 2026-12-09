//===- dqmm_stream.hpp - the kernel of the dqmm_s image ----------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core of the dqmm_s image (dqmm/iron/dqmm_s_design.py) does, for each panel: `fill` times dq_fill (a Q4_K chunk from stream
// port 1 -> bf16 W in L1; the core DMA sends it to the mem tile), then `lb` times the asm leaf kernel/asm/mm_steps.s (the panel W
// from port 0, x from port 1, the 64 x 64 output tile in the accumulators, y into L1; GLU: into gu, then glu_rows -> y). The dequant
// is the one of dqmm (dqmm_dequant.hpp): the same W bits. The counts of the call (fill, lb, GLU, steps, panels) are the RTP words of
// the core; the host gives `go` after them (host/dqmm_seq.hpp). The kernel takes the locks of the W and y slots.
//
// The core DMA ring is [W_0 .. W_(F_MAX - 1), Y_0, Y_1]: the call starts it at W_(F_MAX - fill), so the W slot of fill i is
// (F_MAX - fill + i) mod 2 (F_MAX is even); y block i goes to Y_(i mod 2); the ring is closed at its start BD by the host.
// With an odd fill, or one y block a panel, the two slots would be used one after the other (slot 1 twice in a row) and the
// semaphore with 2 units lets the core write a slot that the DMA still reads. So the core keeps one unit of the semaphore for the
// whole call (one slot at a time) and gives it back after the last panel.
//
// Before you include this file, include the params header of the image and set the alias: namespace params = dqmm_s;
//
//===----------------------------------------------------------------------===//

#pragma once

// The chunk dequant: Q4_K (dqmm_dequant.hpp) or, design q8w, Q8_0 (dqmm_q8_dequant.hpp; the .cc defines DQMM_DEQUANT_HDR).
#ifndef DQMM_DEQUANT_HDR
#define DQMM_DEQUANT_HDR "dqmm_dequant.hpp"
#endif
#include DQMM_DEQUANT_HDR
#include "dqmm_act.hpp"

extern "C" void mm_steps(bfloat16 *y, int steps); // kernel/asm/mm_steps.s

namespace dqmm_kernel {
using namespace params;

inline constexpr int PORT_QX = 1;                    // stream port of Q4_K and x (iron: CORE_PORT_QX)
inline constexpr int READ_BYTES = 128;               // a 1024 bit stream read
inline constexpr int CHUNK_READS = CHUNK_BYTES / READ_BYTES;
static_assert(CHUNK_READS * READ_BYTES == CHUNK_BYTES, "a Q4_K chunk is whole 1024 bit reads");

/// One Q4_K chunk from the stream port into L1.
__attribute__((noinline)) void read_chunk(uint8 *restrict q) {
  v64bfloat16 *restrict p = (v64bfloat16 *)q;
#pragma clang loop min_iteration_count(CHUNK_READS)
  for (int i = 0; i < CHUNK_READS; i++)
    p[i] = get_ss_v64bfloat16(PORT_QX);
}

/// One Q4_K chunk from the stream -> its bf16 W [KB][N_TILE][K_INNER] in w.
__attribute__((noinline)) void fill_chunk(uint8 *q, bf16 *w, uint8 *scale_l1, bf16 *pick) {
  read_chunk(q);
  dequant_chunk(w, q, scale_l1, pick);
}

// The GLU epilogue. The sigmoid: e = 2^(-|g| log2 e), r = 1 / (1 + e) by two Newton steps from a linear guess
// (dqmm_panel.hpp: the same operations in the same order, from the same bf16 gate | up: the same bits as the image).
inline constexpr float NEG_LOG2E = -1.4426950408889634f;
inline constexpr float RCP_C0 = 24.0f / 17.0f;
inline constexpr float RCP_C1 = 8.0f / 17.0f;
inline constexpr int RCP_STEPS = 2;
inline constexpr int GLU_HALF = N_TILE / 2; // g lanes, then u lanes; the y columns of a panel
inline constexpr int GLU_ROWS = 4;          // rows of a trip, stage by stage: the chain of one row is latency bound
static_assert(L_BLOCK % GLU_ROWS == 0, "the GLU epilogue takes GLU_ROWS rows a trip");

/// One tile: gu [L_BLOCK][g | u] bf16 -> y [L_BLOCK][GLU_HALF] = bf16(bf16(silu(g)) u). sigmoid(g) = r (g >= 0) or e r.
__attribute__((noinline)) void glu_rows(const bf16 *restrict gu, bf16 *restrict y) {
  using vf = aie::vector<float, GLU_HALF>;
  const vf two = aie::broadcast<float, GLU_HALF>(2.0f);
  const vf c0 = aie::broadcast<float, GLU_HALF>(RCP_C0);
  const vf k_neg = aie::broadcast<float, GLU_HALF>(NEG_LOG2E);
  const vf k_pos = aie::broadcast<float, GLU_HALF>(-NEG_LOG2E);
#pragma clang loop min_iteration_count(L_BLOCK / GLU_ROWS)
  for (int r0 = 0; r0 < L_BLOCK; r0 += GLU_ROWS) {
    vf gf[GLU_ROWS], e[GLU_ROWS], d[GLU_ROWS], rv[GLU_ROWS];
    aie::vector<bf16, GLU_HALF> u[GLU_ROWS];
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) {
      aie::vector<bf16, N_TILE> row = aie::load_v<N_TILE>(gu + (r0 + i) * N_TILE);
      aie::accum<accfloat, GLU_HALF> ga;
      ga.from_vector(row.extract<GLU_HALF>(0));
      gf[i] = ga.to_vector<float>();
      u[i] = row.extract<GLU_HALF>(1);
    }
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++)
      e[i] = aie::exp2<float>(aie::min(aie::mul(gf[i], k_neg).to_vector<float>(), aie::mul(gf[i], k_pos).to_vector<float>()));
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) {
      d[i] = aie::add(e[i], 1.0f);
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
      aie::vector<bf16, GLU_HALF> s = aie::mul(gf[i], sig).to_vector<bf16>();
      aie::store_v(y + (r0 + i) * GLU_HALF, aie::mul(s, u[i]).to_vector<bf16>());
    }
  }
}
} // namespace dqmm_kernel

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One time: round to nearest even in each fp32 -> bf16 narrowing (the dequant and the vst.conv of the leaf; the
/// host reference does the same), and the picker matrix of the dequant.
extern "C" void dq_init(bf16 *pick) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  dqmm_kernel::fill_pick(pick);
}

/// One panel of the call (the core calls it forever; the call is the RTP words and the lock `go`). The int32 arguments are the lock values.
extern "C" void dq_panel_dyn(int32_t *rtp, uint8 *q, bf16 *w0, bf16 *w1, bf16 *y0, bf16 *y1, bf16 *gu, uint8 *scale_l1, bf16 *pick,
                             int32_t w_prod, int32_t w_cons, int32_t y_prod, int32_t y_cons, int32_t go) {
  static int left, fill, lb, glu, steps, act; // the counts of the call (the core keeps them between panels)
  static bool hold_w, hold_y;            // the call keeps one unit of the semaphore of the W or the y slots
  while (left == 0) {                    // a call with no panel for this core waits here for the next one
    acquire_greater_equal(rtp, go, 1);
    const int32_t word = ((volatile int32_t *)rtp)[params::RTP_IDX_PARAMS], panels = ((volatile int32_t *)rtp)[params::RTP_IDX_PANELS];
    fill = word & ((1 << params::RTP_FILL_BITS) - 1);
    lb = (word >> params::RTP_LB_SHIFT) & 3;
    glu = (word >> params::RTP_GLU_SHIFT) & 1;
    act = ((unsigned)word >> params::RTP_ACT_SHIFT) & 3;
    steps = ((unsigned)word >> params::RTP_STEPS_SHIFT) & ((1u << (params::RTP_ACT_SHIFT - params::RTP_STEPS_SHIFT)) - 1);
    left = panels;
    hold_w = (fill & 1) != 0;
    hold_y = lb == 1;
    if (left > 0) {
      if (hold_w) acquire_greater_equal(w0, w_prod, 1);
      if (hold_y) acquire_greater_equal(y0, y_prod, 1);
    }
  }
  trace_sync0();
  const int first = params::F_MAX - fill; // the ring starts at W_first: the W slot of fill i is (first + i) mod 2
  for (int i = 0; i < fill; i++) {
    bf16 *w = ((first + i) & 1) ? w1 : w0;
    acquire_greater_equal(w, w_prod, 1);
    dqmm_kernel::fill_chunk(q, w, scale_l1, pick);
    release(w, w_cons, 1);
  }
  for (int i = 0; i < lb; i++) {
    bf16 *ys = (i & 1) ? y1 : y0;
    acquire_greater_equal(ys, y_prod, 1);
    if (glu) {
      mm_steps(gu, steps);
      dqmm_kernel::glu_rows(gu, ys);
    } else {
      mm_steps(ys, steps);
      if (act) dqmm_act::apply_bf16(ys, params::L_BLOCK * 2, act);
    }
    release(ys, y_cons, 1);
  }
  trace_sync1();
  if (--left == 0) {
    if (hold_w) release(w0, w_prod, 1);
    if (hold_y) release(y0, y_prod, 1);
  }
}
