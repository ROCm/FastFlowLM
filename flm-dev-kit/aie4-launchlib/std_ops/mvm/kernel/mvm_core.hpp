//===- mvm_core.hpp - One core of mvm, one call a launch ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RTP: one packed word (RTP_IDX_PARAMS): the chunks of a panel (K / CHUNK_K), the panels of this core
// (RTP_PANELS_OFFSET), act (RTP_ACT_OFFSET), norm (RTP_NORM_OFFSET), xh (RTP_XH_OFFSET). x comes one time a launch (the x slot,
// a broadcast to the column) and starts the launch: the core body takes the x lock, then calls the kernel. Each chunk comes into w0 / w1 (q4k_kernel.hpp). One y goes out for
// each panel: PANEL_ROWS rows bf16(act(y)), or with GLU, the PANEL_ROWS / 2 values
// h = bf16(bf16(act(gate)) up) of a [gate | up] panel (act: ACT_NONE, ACT_GELU, ACT_SILU). Norm mode: the slot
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
inline constexpr int ACT_LANES = PANEL_ROWS / 2; // lanes of an activation vector: the gate lanes, then the up lanes
inline constexpr float GELU_C = 0.7978845608028654f; // sqrt(2 / pi)
inline constexpr float GELU_K = 0.044715f;

/// bf16(act(g)) for N lanes. h = g / 2; silu: act = h (1 + tanh(h)); GELU, tanh form: act = h (1 + tanh(u)),
/// u = sqrt(2 / pi) (g + 0.044715 g^3). The tanh is the one of the core (aie::tanh<bfloat16>, not bit-exact to a
/// libm tanh). ACT_NONE: g. The caller sets the rounding mode conv_even.
template <int N>
static inline __attribute__((always_inline)) aie::vector<bfloat16, N> activate(aie::vector<bfloat16, N> g, int act) {
  if (act == ACT_NONE)
    return g;
  using vf = aie::vector<float, N>;
  aie::accum<accfloat, N> ga;
  ga.from_vector(g);
  const vf gf = ga.template to_vector<float>();
  const vf h = aie::mul(gf, 0.5f).template to_vector<float>();
  vf u = h;
  if (act == ACT_GELU) {
    const vf g2 = aie::mul(gf, gf).template to_vector<float>();
    aie::accum<accfloat, N> c(aie::broadcast<float, N>(GELU_C));
    const vf p = aie::mac(c, g2, aie::broadcast<float, N>(GELU_C * GELU_K)).template to_vector<float>();
    u = aie::mul(gf, p).template to_vector<float>();
  }
  aie::accum<accfloat, N> t;
  t.from_vector(aie::tanh<bfloat16>(u));
  return aie::mac(aie::accum<accfloat, N>(h), h, t.template to_vector<float>()).template to_vector<bfloat16>();
}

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

namespace mvm_kernel {

/// One launch of a core: x is in the slot (the core body took the x lock before the call), and the host wrote
/// the RTP word before it sent x. Do not take the x lock here: Peano can move a load of the RTP word in front
/// of a lock intrinsic (it orders only the accesses of its pointer), and the core then reads the old word.
/// The int32 arguments are lock values, then the packet id of y. y_out is the y slot: the kernel writes the
/// packet header in word Y_HDR_IDX and the data at Y_DATA_OFFSET; the MM2S BD sends both. The xh bit of the
/// RTP word: at the end, send [x | h'] (XH_LEN bf16) through the y slot in pieces of Y_LEN, packet PKT_XH.
inline void launch(uint8_t *restrict w0, uint8_t *restrict w1, bfloat16 *xl, bfloat16 *restrict y_out,
                   const int32_t *restrict rtp, const bfloat16 *restrict pick, int32_t *restrict pp,
                   int32_t w_prod, int32_t w_cons, int32_t x_prod, int32_t y_prod, int32_t y_cons, int32_t y_pkt) {
  using namespace params;
  bfloat16 *restrict yd = y_out + Y_DATA_OFFSET;
  int32_t *restrict y_hdr = reinterpret_cast<int32_t *>(y_out) + Y_HDR_IDX;
  const int32_t word = rtp[RTP_IDX_PARAMS];
  const int chunks = word & ((1 << RTP_PANELS_OFFSET) - 1);
  const int panels = (word >> RTP_PANELS_OFFSET) & ((1 << (RTP_ACT_OFFSET - RTP_PANELS_OFFSET)) - 1);
  const int act = (word >> RTP_ACT_OFFSET) & 3;
  const int sends_xh = (word >> RTP_XH_OFFSET) & 1;
  if (((word >> RTP_NORM_OFFSET) & 1) && (panels > 0 || sends_xh)) {
    const aie::rounding_mode rm = aie::get_rounding();
    aie::set_rounding(aie::rounding_mode::conv_even);
    mvm_kernel::add_norm(xl, xl, xl + D, xl + 2 * D);
    aie::set_rounding(rm);
  }
  if (panels > 0) {
    // The x part of a chunk is the same for each panel: make it one time (on the stack, bank 0).
    q4k::XChunk xc[X_K / CHUNK_K];
    for (int c = 0; c < chunks; ++c)
      xc[c] = q4k::x_chunk(xl + c * CHUNK_K);
    uint8_t *const w[2] = {w0, w1};
#pragma clang loop min_iteration_count(1)
    for (int p = 0; p < panels; ++p) {
      q4k::acc_t y = aie::zeros<accfloat, PANEL_ROWS>();
#pragma clang loop min_iteration_count(1)
      for (int c = 0; c < chunks; ++c) {
        const int si = pp[PP_IDX_W];
        pp[PP_IDX_W] = si ^ 1;
        acquire_greater_equal(w[si], w_cons, 1);
        q4k::chunk(y, w[si], xl + c * CHUNK_K, xc[c], pick);
        release(w[si], w_prod, 1);
      }
      acquire_greater_equal(y_out, y_prod, 1);
      *y_hdr = y_pkt;
      if constexpr (GLU) {
        // h = bf16(bf16(act(g)) u)
        using namespace mvm_kernel;
        const aie::rounding_mode rm = aie::get_rounding();
        aie::set_rounding(aie::rounding_mode::conv_even);
        aie::vector<bfloat16, PANEL_ROWS> gu = y.to_vector<bfloat16>();
        aie::vector<bfloat16, ACT_LANES> sg = activate<ACT_LANES>(gu.extract<ACT_LANES>(0), act);
        aie::store_v(yd, aie::mul(sg, gu.extract<ACT_LANES>(1)).to_vector<bfloat16>());
        aie::set_rounding(rm);
      } else if (act == ACT_NONE) {
        aie::store_v(yd, y.to_vector<bfloat16>());
      } else {
        using namespace mvm_kernel;
        const aie::rounding_mode rm = aie::get_rounding();
        aie::set_rounding(aie::rounding_mode::conv_even);
        aie::vector<bfloat16, PANEL_ROWS> yb = y.to_vector<bfloat16>();
        aie::store_v(yd, activate<ACT_LANES>(yb.extract<ACT_LANES>(0), act));
        aie::store_v(yd + ACT_LANES, activate<ACT_LANES>(yb.extract<ACT_LANES>(1), act));
        aie::set_rounding(rm);
      }
      release(y_out, y_cons, 1);
    }
  }
  if (sends_xh) { // one packet PKT_XH a piece; the shim BD takes all pieces (FoT off)
    for (int i = 0; i < XH_LEN; i += Y_LEN) {
      acquire_greater_equal(y_out, y_prod, 1);
      *y_hdr = PKT_XH;
      aie::store_v(yd, aie::load_v<Y_LEN>(xl + i));
      release(y_out, y_cons, 1);
    }
  }
  release(xl, x_prod, 1);
}

} // namespace mvm_kernel

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One launch of a core (arguments: mvm_kernel::launch).
extern "C" void mvm_core(uint8_t *restrict w0, uint8_t *restrict w1, bfloat16 *xl, bfloat16 *restrict y_out,
                         const int32_t *restrict rtp, const bfloat16 *restrict pick, int32_t *restrict pp,
                         int32_t w_prod, int32_t w_cons, int32_t x_prod, int32_t y_prod, int32_t y_cons,
                         int32_t y_pkt) {
  trace_sync0(); // trace sync points (make trace): the start and the end of the launch
  mvm_kernel::launch(w0, w1, xl, y_out, rtp, pick, pp, w_prod, w_cons, x_prod, y_prod, y_cons, y_pkt);
  trace_sync1();
}
