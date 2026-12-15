//===- dqmm_panel.hpp - dequant + MMAC bf16 matmul, one panel a call -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one panel: y[L_BLOCK x N_OUT] = x[L_BLOCK x K_TOTAL]
// W[N_TILE x K_TOTAL]^T. For each K chunk: dequantize the chunk one time into
// W[KB][N_TILE][K_INNER], and multiply it into each M tile (the fp32 partial
// sums stay in L1). The last chunk writes bf16 y (GLU: h = bf16(bf16(silu(g))
// u)). BF16W: the chunk is W; there is no dequant.
//
// Before you include this file, include the params header of the program and
// set the alias: namespace params = <program>;  (dqmm/iron/dqmm_design.py has
// the numbers, the buffers and the locks.)
//
//===----------------------------------------------------------------------===//

#pragma once

// The chunk dequant: Q4_K (dqmm_dequant.hpp) or, design q8w, Q8_0 (dqmm_q8_dequant.hpp; the .cc defines DQMM_DEQUANT_HDR).
#ifndef DQMM_DEQUANT_HDR
#define DQMM_DEQUANT_HDR "dqmm_dequant.hpp"
#endif
#include DQMM_DEQUANT_HDR

namespace dqmm_kernel {
using namespace params;

/// The locks of the kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned x_prod, x_cons, q_prod, q_cons, y_prod, y_cons;
};

// The sigmoid: e = 2^(-|g| log2 e), r = 1 / (1 + e) by two Newton steps from
// a linear guess. On [1, 2], 24/17 - 8/17 d is in 1/17 of 1/d; each step
// squares the error.
inline constexpr float NEG_LOG2E = -1.4426950408889634f;
inline constexpr float RCP_C0 = 24.0f / 17.0f;
inline constexpr float RCP_C1 = 8.0f / 17.0f;
inline constexpr int RCP_STEPS = 2;
inline constexpr int GLU_HALF = N_TILE / 2; // g lanes, then u lanes

/// One M tile of the panel from the partial sums in L1, g | u in a row ->
/// h = bf16(bf16(silu(g)) u), N_OUT wide. sigmoid(g) = r (g >= 0) or e r. GLU_ROWS rows at a time, stage by stage:
/// the rows are independent and the chain of one row is latency bound.
inline constexpr int GLU_ROWS = 4;
__attribute__((noinline)) void glu_tile(const v64accfloat *restrict acc, bf16 *restrict y, int col = 0) {
  using vf = aie::vector<float, GLU_HALF>;
  const vf two = aie::broadcast<float, GLU_HALF>(2.0f);
  const vf c0 = aie::broadcast<float, GLU_HALF>(RCP_C0);
  const vf k_neg = aie::broadcast<float, GLU_HALF>(NEG_LOG2E);
  const vf k_pos = aie::broadcast<float, GLU_HALF>(-NEG_LOG2E);
#pragma clang loop min_iteration_count(M / GLU_ROWS)
  for (int r0 = 0; r0 < M; r0 += GLU_ROWS) {
    vf gf[GLU_ROWS], e[GLU_ROWS], d[GLU_ROWS], rv[GLU_ROWS];
    aie::vector<bf16, GLU_HALF> u[GLU_ROWS];
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) {
      aie::vector<bf16, N_TILE> gu = aie::accum<accfloat, N_TILE>(acc[r0 + i]).to_vector<bf16>();
      aie::accum<accfloat, GLU_HALF> ga;
      ga.from_vector(gu.extract<GLU_HALF>(0));
      gf[i] = ga.to_vector<float>();
      u[i] = gu.extract<GLU_HALF>(1);
    }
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
      aie::vector<bf16, GLU_HALF> s = aie::mul(gf[i], sig).to_vector<bf16>();
      aie::store_v(y + (r0 + i) * N_OUT + col, aie::mul(s, u[i]).to_vector<bf16>());
    }
  }
}

/// One M tile against the chunk: acc += x[M x K_CHUNK] W^T.
inline __attribute__((always_inline)) void mm_chunk(v64accfloat *acc, const bf16 *restrict x,
                                                    const bf16 *restrict W, bool first) {
  int zero_acc = first;
  // The staging of step kb + 1 goes into za while the MMACs of step kb read zb.
  load_staging((v64bfloat16 *)W);
#pragma clang loop min_iteration_count(KB - 1)
  for (int kb = 0; kb < KB - 1; kb++) {
    staging_to_matrix_m32x64bfloat16();
    load_staging((v64bfloat16 *)(W + (kb + 1) * N_TILE * K_INNER));
    const bf16 *xr = x + kb * K_INNER;
#pragma unroll
    for (int r = 0; r < M; r++)
      acc[r] = mac_conf(*(const v32bfloat16 *)(xr + r * K_CHUNK), acc[r], zero_acc);
    zero_acc = 0;
  }
  staging_to_matrix_m32x64bfloat16();
  const bf16 *xr = x + (KB - 1) * K_INNER;
#pragma unroll
  for (int r = 0; r < M; r++)
    acc[r] = mac_conf(*(const v32bfloat16 *)(xr + r * K_CHUNK), acc[r], zero_acc);
}

#ifndef DQMM_DYN // step 1 study: the dyn programs have panel_dyn (dqmm_panel_dyn.hpp)
/// One panel. x, qw, y: the two slots of each. The x and q slots go back to
/// slot 0 at the end of a panel (K_CHUNKS is even); pp[PP_IDX_Y] is the y
/// slot.
void panel(bf16 *const x[2], uint8 *const qw[2], bf16 *const y[2], bf16 *restrict W, float *restrict acc_l1,
           uint8 *restrict scale_l1, const bf16 *restrict pick, int32_t *restrict pp, const Locks &lk) {
  static_assert((K_CHUNKS & 1) == 0, "the x and q slots go back to slot 0 at the end of a panel");
#pragma clang loop min_iteration_count(K_CHUNKS)
  for (int kc = 0; kc < K_CHUNKS; kc++) {
    uint8 *q = qw[kc & 1];
    acquire_greater_equal(q, lk.q_cons, 1);
    const bf16 *Wc = W;
    if constexpr (BF16W) {
      Wc = (const bf16 *)q; // the chunk is W: its slot goes back after the last M tile
    } else {
      dequant_chunk(W, q, scale_l1, pick);
      release(q, lk.q_prod, 1);
    }

    for (int mt = 0; mt < M_TILES; mt++) {
      bf16 *xs = x[(kc * M_TILES + mt) & 1];
      v64accfloat *pacc = (v64accfloat *)(acc_l1 + mt * M * N_TILE);
      v64accfloat acc[M];
#pragma unroll
      for (int r = 0; r < M; r++)
        acc[r] = kc != 0 ? pacc[r] : undef_v64accfloat();

      acquire_greater_equal(xs, lk.x_cons, 1);
      mm_chunk(acc, xs, Wc, kc == 0);
      release(xs, lk.x_prod, 1);

      if (kc != K_CHUNKS - 1) {
#pragma unroll
        for (int r = 0; r < M; r++)
          pacc[r] = acc[r];
        continue;
      }
      bf16 *ys = y[pp[PP_IDX_Y]];
      acquire_greater_equal(ys, lk.y_prod, 1);
      if constexpr (GLU) {
        // Through L1: M accumulators given by pointer go to the stack.
#pragma unroll
        for (int r = 0; r < M; r++)
          pacc[r] = acc[r];
        glu_tile(pacc, ys);
      } else {
#pragma unroll
        for (int r = 0; r < M; r++)
          aie::store_v(ys + r * N_OUT, aie::accum<accfloat, N_TILE>(acc[r]).to_vector<bf16>());
      }
      release(ys, lk.y_cons, 1);
      pp[PP_IDX_Y] ^= 1;
    }
    if constexpr (BF16W)
      release(q, lk.q_prod, 1);
  }
}
#endif // DQMM_DYN

} // namespace dqmm_kernel

/// pp[0 .. n) = 0. The core calls it one time, before its loop.
// Called one time: no optimization (the pipelined loop was 288 B of the 16128 B of program memory).
extern "C" __attribute__((optnone, noinline)) void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

#ifndef DQMM_DYN
/// One panel (dqmm_kernel::panel). The int32 arguments are the lock values.
extern "C" void dequant_mm_panel(bf16 *x0, bf16 *x1, uint8 *q0, uint8 *q1, bf16 *y0, bf16 *y1, bf16 *W, float *acc_l1,
                                 uint8 *scale_l1, bf16 *pick, int32_t *pp, int32_t x_prod, int32_t x_cons,
                                 int32_t q_prod, int32_t q_cons, int32_t y_prod, int32_t y_cons) {
  // Round to nearest even in each fp32 -> bf16 narrowing (the host reference
  // does the same).
  aie::set_rounding(aie::rounding_mode::conv_even);
  bf16 *const x[2] = {x0, x1};
  uint8 *const qw[2] = {q0, q1};
  bf16 *const y[2] = {y0, y1};
  const dqmm_kernel::Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)q_prod,
                              (unsigned)q_cons, (unsigned)y_prod, (unsigned)y_cons};
  trace_sync0(); // trace sync points (make trace): the start and the end of the panel
  dqmm_kernel::panel(x, qw, y, W, acc_l1, scale_l1, pick, pp, lk);
  trace_sync1();
}
#endif // DQMM_DYN
