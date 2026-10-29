//===- mvm.cc - Q4_K matrix-vector product, x resident in L1 ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One core of the mvm app: rtp[0] chunks per panel (K / 256) | MV_NORM,
// rtp[1] panels. x comes once (the x slot, of which the first K count), then
// each chunk's s|m|S|M into sm0 / sm1 and its q on the core stream
// (q4k_kernel.hpp); one y of 64 rows out per panel. Norm mode: the slot is
// [h | r | w] and x = rmsnorm(h + r) w is made here (mvm_design.h).
//
//===----------------------------------------------------------------------===//

#include "q4k_kernel.hpp"
#include "mvm_design.h"

/// slot = [h | r | w] -> [bf16(h' w s) | h'], h' = bf16(h + r), s = 1 / rms(h'):
/// the rms app's add (apps/rms/kernels/rms.cc), bit for bit.
static inline __attribute__((always_inline)) void add_norm(bfloat16 *restrict o, const bfloat16 *restrict x,
                                                           const bfloat16 *restrict r, const bfloat16 *restrict w) {
  using v32bf = aie::vector<bfloat16, 32>;
  bfloat16 *restrict h = o + MV_D;
  acc32_t s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
  for (int i = 0; i < MV_D; i += 64)
    chess_prepare_for_pipelining chess_loop_range(MV_D / 64, MV_D / 64) {
      acc32_t a0, a1;
      a0.from_vector(aie::load_v<32>(x + i));
      a1.from_vector(aie::load_v<32>(x + i + 32));
      a0 = aie::add(a0, aie::load_v<32>(r + i));
      a1 = aie::add(a1, aie::load_v<32>(r + i + 32));
      v32bf h0 = a0.to_vector<bfloat16>(), h1 = a1.to_vector<bfloat16>();
      aie::store_v(h + i, h0);
      aie::store_v(h + i + 32, h1);
      s0 = aie::mac(s0, h0, h0);
      s1 = aie::mac(s1, h1, h1);
    }
  const float s =
      aie::invsqrt(aie::reduce_add(aie::add(s0.to_vector<float>(), s1.to_vector<float>())) * (1.0f / MV_D) + MV_EPS);
  const bfloat16 *restrict hr = o + MV_D;
  for (int i = 0; i < MV_D; i += 64)
    chess_prepare_for_pipelining chess_loop_range(MV_D / 64, MV_D / 64) {
      f32x32 p0 = aie::mul(aie::load_v<32>(hr + i), aie::load_v<32>(w + i)).to_vector<float>();
      f32x32 p1 = aie::mul(aie::load_v<32>(hr + i + 32), aie::load_v<32>(w + i + 32)).to_vector<float>();
      aie::store_v(o + i, aie::mul(p0, s).to_vector<bfloat16>());
      aie::store_v(o + i + 32, aie::mul(p1, s).to_vector<bfloat16>());
    }
}

extern "C" void mvm(const uint8_t *restrict sm0, const uint8_t *restrict sm1,
                    bfloat16 *xl, bfloat16 *restrict y_out,
                    const int32_t *restrict rtp, bfloat16 *restrict pick) {
  q4k_init((bfloat16(*)[32])pick);
  const int chunks = rtp[0] & 0xffff;
  const int panels = rtp[1];
  if (panels == 0)
    return;
  acquire_greater_equal(MV_LK_X_CONS + LOCK_BASE, 1);
  if (rtp[0] & MV_NORM) {
    const aie::rounding_mode rm = aie::get_rounding();
    aie::set_rounding(aie::rounding_mode::conv_even);
    add_norm(xl, xl, xl + MV_D, xl + 2 * MV_D);
    aie::set_rounding(rm);
  }
  // core 0_0 sends [x | h'] (the other cores' lock goes unused)
  release(MV_LK_XH_CONS + LOCK_BASE, 1);
  unsigned si = 0;
  for (int p = 0; p < panels; ++p) chess_loop_range(1, ) {
    acc_t y = aie::zeros<accfloat, 64>();
    for (int c = 0; c < chunks; ++c) chess_loop_range(1, ) {
      const uint8_t *sm = si ? sm1 : sm0;
      si ^= 1;
      acquire_greater_equal(sm, MV_LK_W_CONS + LOCK_BASE, 1);
      q4k_chunk(y, sm, xl + c * CHUNK_K);
      release(sm, MV_LK_W_PROD + LOCK_BASE, 1);
    }
    acquire_greater_equal(MV_LK_Y_PROD + LOCK_BASE, 1);
    aie::store_v(y_out, y.to_vector<bfloat16>());
    release(MV_LK_Y_CONS + LOCK_BASE, 1);
  }
  release(MV_LK_X_PROD + LOCK_BASE, 1);
}
