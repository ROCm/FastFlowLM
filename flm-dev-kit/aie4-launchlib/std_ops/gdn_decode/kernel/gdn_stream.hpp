//===- gdn_stream.hpp - gated delta rule, one head, S' on the stream -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The STREAM=1 pieces of FLM_Xclbin_AIE4/Gate_Delta_Net_decode_single_tile
// (common.hpp, kernel_stream.cc, via decode_block), for one decode token of one v head:
//
//   w  = S k,  z = S q                       (phase A)
//   u  = b v - (a b) w,  o = a z + (k . q) u  (u/o step)
//   S' = a S + u k^T                          (phase B, onto the core stream)
//
// S is fp32 [v 128][k 128] as four slabs of 32 v rows; in L1 a slab is
// [k 128][32 v], column k one 32-lane vector.  a is the decay, b beta.
//
//===----------------------------------------------------------------------===//
#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

#define GDN_INLINE __attribute__((always_inline)) inline

namespace gdns {

constexpr unsigned DK = 128;      // columns of S: k, q
constexpr unsigned R = 32;        // rows per slab = fp32 lanes per vector
constexpr unsigned NUM_SLABS = 4; // slabs per head

using vf = aie::vector<float, R>;
using accf = aie::accum<accfloat, R>;
using vo = aie::vector<bfloat16, R>;

GDN_INLINE vf bf16_to_f32(const bfloat16 *p) {
  accf t;
  t.from_vector(aie::load_v<R>(p));
  return t.to_vector<float>();
}

// One fp32 column, 2 stream words.
GDN_INLINE void put_f32(vf x, bool tlast) {
  put_ms(v16int32(x.extract<16>(0).cast_to<int32_t>()), false);
  put_ms(v16int32(x.extract<16>(1).cast_to<int32_t>()), tlast);
}

struct Head {
  float a, b, ab, kq;
};

struct WZ {
  vf w, z;
};

// Phase A alone (slab 0): two partial sums hide the fp32 MAC latency. The
// loops are pipelined, not unrolled: a core's program is 16 KiB (one PM bank).
GDN_INLINE WZ phase_a(const float *restrict S, const float *restrict KF, const float *restrict QF) {
  accf w0 = aie::zeros<accfloat, R>(), z0 = w0, w1 = w0, z1 = w0;
  for (unsigned j = 0; j < DK; j += 2)
    chess_prepare_for_pipelining chess_loop_range(DK / 2, DK / 2) {
      const vf c0 = aie::load_v<R>(S + j * R), c1 = aie::load_v<R>(S + (j + 1) * R);
      w0 = aie::mac(w0, c0, KF[j]);
      z0 = aie::mac(z0, c0, QF[j]);
      w1 = aie::mac(w1, c1, KF[j + 1]);
      z1 = aie::mac(z1, c1, QF[j + 1]);
    }
  return {aie::add(w0, w1.to_vector<float>()).to_vector<float>(), aie::add(z0, z1.to_vector<float>()).to_vector<float>()};
}

struct UO {
  vf u;
  vo o;
};

// u and o of slab s; v is the head's 128 bf16.
GDN_INLINE UO u_and_o(const WZ &wz, const bfloat16 *restrict v, unsigned s, const Head &hd) {
  const vf vs = bf16_to_f32(v + s * R);
  accf ua = aie::mul(vs, hd.b);
  ua = aie::msc(ua, wz.w, hd.ab);
  const vf u = ua.to_vector<float>();
  accf oa = aie::mul(wz.z, hd.a);
  oa = aie::mac(oa, u, hd.kq);
  return {u, oa.to_vector<bfloat16>()};
}

// Phase B alone (last slab): S'_j = a S_j + u k[j], onto the stream.
GDN_INLINE void phase_b_put(const float *restrict SB, const float *restrict KF, float a, vf u) {
  for (unsigned j = 0; j < DK; ++j)
    chess_prepare_for_pipelining chess_loop_range(DK, DK) {
      accf t = aie::mul(aie::load_v<R>(SB + j * R), a);
      t = aie::mac(t, u, KF[j]);
      put_f32(t.to_vector<float>(), false);
    }
}

// B of slab s beside A of slab s + 1: two independent chains hide each
// other's MAC latency, and one k[j] load serves both.
GDN_INLINE WZ phase_ab_put(const float *restrict SB, const float *restrict SA, const float *restrict KF,
                           const float *restrict QF, float a, vf u) {
  accf w = aie::zeros<accfloat, R>(), z = w;
  for (unsigned j = 0; j < DK; ++j)
    chess_prepare_for_pipelining chess_loop_range(DK, DK) {
      const float kj = KF[j];
      accf t = aie::mul(aie::load_v<R>(SB + j * R), a);
      t = aie::mac(t, u, kj);
      put_f32(t.to_vector<float>(), false);
      const vf c = aie::load_v<R>(SA + j * R);
      w = aie::mac(w, c, kj);
      z = aie::mac(z, c, QF[j]);
    }
  return {w.to_vector<float>(), z.to_vector<float>()};
}

} // namespace gdns
