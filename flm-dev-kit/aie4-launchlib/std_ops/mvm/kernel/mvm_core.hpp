//===- mvm_core.hpp - One core of mvm, one call a launch ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RTP: RTP_IDX_CHUNKS (chunks of a panel, K / CHUNK_K), RTP_IDX_PANELS
// (panels of this core), RTP_IDX_NORM. x comes one time (the x slot; the
// first K count). Then for each chunk, its s | m | S | M part comes into
// sm0 / sm1 and its q on the core stream (q4k_kernel.hpp). One y goes out for
// each panel: PANEL_ROWS rows, or with GLU, the PANEL_ROWS / 2 values
// h = bf16(bf16(silu(gate)) up) of a [gate | up] panel. Norm mode: the slot
// is [h | r | w], and the kernel makes x = rmsnorm(h + r) w.
//
// Before you include this file, include the params header of the program and
// set the alias: namespace params = <program>;  (mvm/iron/mvm_design.py has
// the numbers.)
//
//===----------------------------------------------------------------------===//

#pragma once

#include "q4k_kernel.hpp"

namespace mvm_kernel {
using namespace params;
using q4k::acc32_t;
using q4k::f32x32;
using bf16x32 = aie::vector<bfloat16, 32>;
inline constexpr int STEP = 64; // bf16 of a loop step (two vectors)
// sigmoid (dqmm's glu_tile): e = 2^(-|g| log2 e), r = 1 / (1 + e) by Newton
// steps from 24/17 - 8/17 d, which is in 1/17 of 1/d on [1, 2].
inline constexpr float NEG_LOG2E = -1.4426950408889634f;
inline constexpr float RCP_C0 = 24.0f / 17.0f;
inline constexpr float RCP_C1 = 8.0f / 17.0f;
inline constexpr int RCP_STEPS = 2;
inline constexpr int GLU_HALF = PANEL_ROWS / 2; // gate lanes, then up lanes

/// slot = [h | r | w] -> [bf16(h' w s) | h'], h' = bf16(h + r), s = 1 / rms(h'):
/// the arithmetic of rms_add, bit for bit.
static inline __attribute__((always_inline)) void add_norm(bfloat16 *restrict o, const bfloat16 *restrict x,
                                                           const bfloat16 *restrict r, const bfloat16 *restrict w) {
  bfloat16 *restrict h = o + D;
  acc32_t s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
#pragma clang loop min_iteration_count(D / STEP)
  for (int i = 0; i < D; i += STEP) {
    acc32_t a0, a1;
    a0.from_vector(aie::load_v<32>(x + i));
    a1.from_vector(aie::load_v<32>(x + i + 32));
    a0 = aie::add(a0, aie::load_v<32>(r + i));
    a1 = aie::add(a1, aie::load_v<32>(r + i + 32));
    bf16x32 h0 = a0.to_vector<bfloat16>(), h1 = a1.to_vector<bfloat16>();
    aie::store_v(h + i, h0);
    aie::store_v(h + i + 32, h1);
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
  }
  const float s =
      aie::invsqrt(aie::reduce_add(aie::add(s0.to_vector<float>(), s1.to_vector<float>())) * (1.0f / D) + EPS);
  const bfloat16 *restrict hr = o + D;
#pragma clang loop min_iteration_count(D / STEP)
  for (int i = 0; i < D; i += STEP) {
    f32x32 p0 = aie::mul(aie::load_v<32>(hr + i), aie::load_v<32>(w + i)).to_vector<float>();
    f32x32 p1 = aie::mul(aie::load_v<32>(hr + i + 32), aie::load_v<32>(w + i + 32)).to_vector<float>();
    aie::store_v(o + i, aie::mul(p0, s).to_vector<bfloat16>());
    aie::store_v(o + i + 32, aie::mul(p1, s).to_vector<bfloat16>());
  }
}

} // namespace mvm_kernel

/// pp[0 .. n) = 0. The core calls it one time, before its loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The picker matrix of q4k::chunk. The core calls it one time.
extern "C" void make_pick(bfloat16 *pick) { q4k::make_pick(pick); }

/// One launch of a core. sends_xh: 1 on the core that sends [x | h'] (its
/// MM2S chain starts with it). The other int32 arguments are lock values.
extern "C" void mvm_core(uint8_t *restrict sm0, uint8_t *restrict sm1, bfloat16 *xl, bfloat16 *restrict y_out,
                    const int32_t *restrict rtp, const bfloat16 *restrict pick, int32_t *restrict pp,
                    int32_t sends_xh, int32_t w_prod, int32_t w_cons, int32_t x_prod, int32_t x_cons,
                    int32_t y_prod, int32_t y_cons, int32_t xh_cons) {
  using namespace params;
  const int chunks = rtp[RTP_IDX_CHUNKS];
  const int panels = rtp[RTP_IDX_PANELS];
  if (panels == 0)
    return;
  acquire_greater_equal(xl, x_cons, 1);
  if (rtp[RTP_IDX_NORM]) {
    const aie::rounding_mode rm = aie::get_rounding();
    aie::set_rounding(aie::rounding_mode::conv_even);
    mvm_kernel::add_norm(xl, xl, xl + D, xl + 2 * D);
    aie::set_rounding(rm);
  }
  if (sends_xh)
    release(xl, xh_cons, 1);
  uint8_t *const sm[2] = {sm0, sm1};
#pragma clang loop min_iteration_count(1)
  for (int p = 0; p < panels; ++p) {
    q4k::acc_t y = aie::zeros<accfloat, PANEL_ROWS>();
#pragma clang loop min_iteration_count(1)
    for (int c = 0; c < chunks; ++c) {
      const int si = pp[PP_IDX_SM];
      pp[PP_IDX_SM] = si ^ 1;
      acquire_greater_equal(sm[si], w_cons, 1);
      q4k::chunk(y, sm[si], xl + c * CHUNK_K, pick);
      release(sm[si], w_prod, 1);
    }
    acquire_greater_equal(y_out, y_prod, 1);
    if constexpr (GLU) {
      // h = bf16(bf16(silu(g)) u), dqmm's glu_tile; sigmoid(g) = r (g >= 0) or e r
      using namespace mvm_kernel;
      const aie::rounding_mode rm = aie::get_rounding();
      aie::set_rounding(aie::rounding_mode::conv_even); // as dqmm
      aie::vector<bfloat16, PANEL_ROWS> gu = y.to_vector<bfloat16>();
      aie::accum<accfloat, GLU_HALF> ga;
      ga.from_vector(gu.extract<GLU_HALF>(0));
      aie::vector<float, GLU_HALF> gf = ga.to_vector<float>();
      aie::vector<float, GLU_HALF> e = aie::exp2<float>(aie::mul(aie::abs(gf), NEG_LOG2E).to_vector<float>());
      aie::vector<float, GLU_HALF> d = aie::add(e, 1.0f); // [1, 2]
      aie::accum<accfloat, GLU_HALF> ra(aie::broadcast<float, GLU_HALF>(RCP_C0));
      aie::vector<float, GLU_HALF> rv = aie::msc(ra, d, RCP_C1).to_vector<float>();
#pragma unroll
      for (int it = 0; it < RCP_STEPS; it++) {
        aie::accum<accfloat, GLU_HALF> t(aie::broadcast<float, GLU_HALF>(2.0f));
        rv = aie::mul(rv, aie::msc(t, d, rv).to_vector<float>()).to_vector<float>();
      }
      aie::vector<float, GLU_HALF> sig = aie::select(rv, aie::mul(e, rv).to_vector<float>(), aie::lt(gf, 0.0f));
      aie::vector<bfloat16, GLU_HALF> sg = aie::mul(gf, sig).to_vector<bfloat16>();
      aie::store_v(y_out, aie::mul(sg, gu.extract<GLU_HALF>(1)).to_vector<bfloat16>());
      aie::set_rounding(rm);
    } else {
      aie::store_v(y_out, y.to_vector<bfloat16>());
    }
    release(y_out, y_cons, 1);
  }
  release(xl, x_prod, 1);
}
