//===- mvm.cc - Q4_K matrix-vector product, x in L1 ------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One core of mvm, one call a launch. RTP: RTP_IDX_CHUNKS (chunks of a
// panel, K / CHUNK_K), RTP_IDX_PANELS (panels of this core), RTP_IDX_NORM.
// x comes one time (the x slot; the first K count). Then for each chunk, its
// s | m | S | M part comes into sm0 / sm1 and its q on the core stream
// (q4k_kernel.hpp). One y of PANEL_ROWS rows goes out for each panel. Norm
// mode: the slot is [h | r | w], and the kernel makes x = rmsnorm(h + r) w.
// The numbers are in mvm_params.hpp (mvm/iron/mvm_design.py).
//
//===----------------------------------------------------------------------===//

#include "mvm_params.hpp"
namespace params = mvm;
#include "q4k_kernel.hpp"

namespace mvm_kernel {
using namespace params;
using q4k::acc32_t;
using q4k::f32x32;
using bf16x32 = aie::vector<bfloat16, 32>;
inline constexpr int STEP = 64; // bf16 of a loop step (two vectors)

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
  using namespace mvm;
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
    aie::store_v(y_out, y.to_vector<bfloat16>());
    release(y_out, y_cons, 1);
  }
  release(xl, x_prod, 1);
}
