//===- gdn_stream.hpp - gated delta rule, one head, S' on the stream -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The streaming step of aie4-prototypes/Gate_Delta_Net_decode_single_tile, for
// one decode token of one v head:
//
//   w  = S k,  z = S q                        (phase A)
//   u  = b v - (a b) w,  o = a z + (k . q) u  (u, o step)
//   S' = a S + u k^T                          (phase B, onto the core stream, gdn_asm.hpp)
//
// S is fp32 [v DV][k DK] as HEAD_SLABS slabs of LANES v rows. In L1 a slab is
// [k DK][v LANES]: column k is one vector. a is the decay, b is beta.
//
//===----------------------------------------------------------------------===//
#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "gdn_asm.hpp"
#include "gdn_decode_params.hpp"

namespace gdn_decode {

using vf = aie::vector<float, LANES>;
using accf = aie::accum<accfloat, LANES>;
using vo = aie::vector<bfloat16, LANES>;

// Phase B (gdn_b_put) and B|A (gdn_ab_put) are hand asm: Peano does not pipeline a loop with put_ms.
static_assert(ASM_DK == DK && ASM_LANES == LANES, "rerun kernel/asm/gen_gdn_asm.py --dk DK");

inline __attribute__((always_inline)) vf bf16_to_f32(const bfloat16 *p) {
  accf t;
  t.from_vector(aie::load_v<LANES>(p));
  return t.to_vector<float>();
}

/// The scalars of a head.
struct Head {
  float a, b, ab, kq;
};

struct WZ {
  vf w, z;
};

/// Phase A of the first slab. Two partial sums hide the fp32 MAC latency.
inline __attribute__((always_inline)) WZ phase_a(const float *restrict S, const float *restrict KF,
                                                 const float *restrict QF) {
  accf w0 = aie::zeros<accfloat, LANES>(), z0 = w0, w1 = w0, z1 = w0;
  // II 6 for 2 columns (bound 4: 4 scalar lda). 4 columns a step spill (12 for 4).
#pragma clang loop min_iteration_count(DK / 2)
  for (int j = 0; j < DK; j += 2) {
    const vf c0 = aie::load_v<LANES>(S + j * LANES), c1 = aie::load_v<LANES>(S + (j + 1) * LANES);
    w0 = aie::mac(w0, c0, KF[j]);
    z0 = aie::mac(z0, c0, QF[j]);
    w1 = aie::mac(w1, c1, KF[j + 1]);
    z1 = aie::mac(z1, c1, QF[j + 1]);
  }
  return {aie::add(w0, w1.to_vector<float>()).to_vector<float>(),
          aie::add(z0, z1.to_vector<float>()).to_vector<float>()};
}

struct UO {
  vf u;
  vo o;
};

/// u and o of slab s. v is the DV bf16 of the head.
inline __attribute__((always_inline)) UO u_and_o(const WZ &wz, const bfloat16 *restrict v, int s,
                                                 const Head &hd) {
  const vf vs = bf16_to_f32(v + s * LANES);
  accf ua = aie::mul(vs, hd.b);
  ua = aie::msc(ua, wz.w, hd.ab);
  const vf u = ua.to_vector<float>();
  accf oa = aie::mul(wz.z, hd.a);
  oa = aie::mac(oa, u, hd.kq);
  return {u, oa.to_vector<bfloat16>()};
}

} // namespace gdn_decode
