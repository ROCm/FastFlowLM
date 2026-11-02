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
//   S' = a S + u k^T                          (phase B, onto the core stream)
//
// S is fp32 [v DV][k DK] as HEAD_SLABS slabs of LANES v rows. In L1 a slab is
// [k DK][v LANES]: column k is one vector. a is the decay, b is beta.
//
//===----------------------------------------------------------------------===//
#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "gdn_decode_params.hpp"

namespace gdn_decode {

using vf = aie::vector<float, LANES>;
using accf = aie::accum<accfloat, LANES>;
using vo = aie::vector<bfloat16, LANES>;

inline __attribute__((always_inline)) vf bf16_to_f32(const bfloat16 *p) {
  accf t;
  t.from_vector(aie::load_v<LANES>(p));
  return t.to_vector<float>();
}

/// One fp32 column: 2 stream words.
inline __attribute__((always_inline)) void put_f32(vf x, bool tlast) {
  put_ms(v16int32(x.extract<16>(0).cast_to<int32_t>()), false);
  put_ms(v16int32(x.extract<16>(1).cast_to<int32_t>()), tlast);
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

/// Phase B of the last slab: S'_j = a S_j + u k[j], onto the stream.
inline __attribute__((always_inline)) void phase_b_put(const float *restrict SB, const float *restrict KF,
                                                       float a, vf u) {
#pragma clang loop min_iteration_count(DK)
  for (int j = 0; j < DK; ++j) {
    accf t = aie::mul(aie::load_v<LANES>(SB + j * LANES), a);
    t = aie::mac(t, u, KF[j]);
    put_f32(t.to_vector<float>(), false);
  }
}

/// Phase B of slab s and phase A of slab s + 1 in one loop. The two chains
/// hide the MAC latency of each other, and one k[j] load serves the two.
inline __attribute__((always_inline)) WZ phase_ab_put(const float *restrict SB, const float *restrict SA,
                                                      const float *restrict KF, const float *restrict QF,
                                                      float a, vf u) {
  accf w = aie::zeros<accfloat, LANES>(), z = w;
#pragma clang loop min_iteration_count(DK)
  for (int j = 0; j < DK; ++j) {
    const float kj = KF[j];
    accf t = aie::mul(aie::load_v<LANES>(SB + j * LANES), a);
    t = aie::mac(t, u, kj);
    put_f32(t.to_vector<float>(), false);
    const vf c = aie::load_v<LANES>(SA + j * LANES);
    w = aie::mac(w, c, kj);
    z = aie::mac(z, c, QF[j]);
  }
  return {w.to_vector<float>(), z.to_vector<float>()};
}

} // namespace gdn_decode
