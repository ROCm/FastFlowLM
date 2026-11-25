//===- rms_gated_mxint8.cc - rms_gated with MX36 x, z and y, one core of the design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_gated_mxint8_design.py) does all the locks. Each launch: rms_gated_mxint8_take_w
// one time (w as fp32 CHUNK_HEADS times, the identity matrix of the dequant), then rms_gated_mxint8_chunk
// for each chunk. x and z come as MX36 units (4 x [E][8 int8]); an identity MX MMAC with E = 126 makes them
// fp32 / 2 (exact): xf = x / 2, zf = z / 2. The rms uses 4 / HEAD and wf = 2 w, so the scales cancel exactly.
// y = (x w s)(z / 2)(1 + tanh(z / 2)) = x w s z sigmoid(z) (VTANH, bf16 out). The conv store fifo pushes y
// as MX36 into an L1 slot; the core DMA sends it. Not bit-exact: the test checks against an fp32 reference.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "rms_gated_mxint8_params.hpp"

namespace rms_gated_mxint8 {

using bf16 = bfloat16;
using v32f = aie::vector<float, 32>;
using v64f = aie::vector<float, 64>;
using v16f = aie::vector<float, 16>;
using accf = aie::accum<accfloat, 32>;

constexpr int VECS = HEAD / 32;           // vectors of a head
constexpr int NVEC = CHUNK_LEN / 32;      // vectors of a chunk
constexpr int UNITS = CHUNK_LEN / 128;    // dequant units of a chunk (4 x 36 B)
constexpr int GROUPS = (CHUNK_HEADS + 15) / 16;

/// The identity MX matrix (B of the MMAC), as moe_combine_mxint8: column c has m = 64 at k = c, E = 126
/// in its own block (c / 32): the dequant gives the value / 2. Unit j (132 B): columns 2j, 2j + 1.
__attribute__((noinline)) void load_identity(int8_t *restrict id) {
  for (int i = 0; i < ID_BYTES / 4; ++i)
    ((int32_t *)id)[i] = 0;
  for (int c = 0; c < 64; ++c) {
    int8_t *col = id + (c / 2) * 132 + (c % 2) * 66 + (c / 32) * 33;
    col[0] = 126;
    col[1 + c % 32] = 64;
  }
  fifo_state_t f;
  for (unsigned j = 0; j < 32; j++) {
    v128mxint8_ebs32_unaligned *restrict pB = (v128mxint8_ebs32_unaligned *)(id + j * 132);
    fifo_ld_reset(pB, f);
    fifo_ld_pop_1d_byte_staging(pB, f, 0, j);
  }
  staging_to_matrix_m64x64mxint8();
}

/// 64 MX values as fp32 (the identity MMAC in the matrix register).
static inline v64f dequant(v64mxint8_ebs8 a) {
  aie::accum<accfloat, 64> yf(mac_conf(a, v64accfloat{}, 1));
  return yf.to_vector<float>();
}

/// 16 partial-sum vectors (16 lanes each) -> lane h = the sum of vector h. Adjacent pairs at each level.
static inline v16f merge(v16f a, v16f b) {
  const v32f ab = aie::concat(a, b);
  return aie::add(aie::filter_even(ab, 1), aie::filter_odd(ab, 1));
}

__attribute__((noinline)) void gate_chunk(const int8_t *restrict x, const int8_t *restrict z,
                                          const float *restrict wf, float *restrict xf, float *restrict zf,
                                          int8_t *restrict y) {
  // x and z as fp32: one 144 B unit (128 values) a pop, as moe_combine_mxint8. x and z in one trip: the
  // restrict pointers keep the loads of a unit free of the stores of the last one.
#pragma clang loop unroll(full)
  for (int u = 0; u < UNITS; u++) {
    v128mxint8_ebs8_unaligned *restrict pa = (v128mxint8_ebs8_unaligned *)(x + u * 144);
    v128mxint8_ebs8_unaligned *restrict pb = (v128mxint8_ebs8_unaligned *)(z + u * 144);
    fifo_state_t fa, fb;
    addr_t ca = 0, cb = 0;
    fifo_ld_reset(pa, fa);
    fifo_ld_reset(pb, fb);
    const v128mxint8_ebs8 a = fifo_ld_pop_2d_byte(pa, fa, 0, 0, ca, 0);
    const v128mxint8_ebs8 b = fifo_ld_pop_2d_byte(pb, fb, 0, 0, cb, 0);
    aie::store_v(xf + u * 128, dequant(extract_v64mxint8_ebs8(a, 0)));
    aie::store_v(xf + u * 128 + 64, dequant(extract_v64mxint8_ebs8(a, 1)));
    aie::store_v(zf + u * 128, dequant(extract_v64mxint8_ebs8(b, 0)));
    aie::store_v(zf + u * 128 + 64, dequant(extract_v64mxint8_ebs8(b, 1)));
  }
  // s = 1 / sqrt(sum / HEAD + EPS) of each head, 16 heads at a time. The sum of squares: even vectors
  // in s0, odd in s1, s0 + s1, the two halves, then a pairwise tree over the 16 heads (merge).
  alignas(64) float sc[GROUPS * 16];
  for (int g = 0; g < GROUPS; g++) {
    v16f t[16];
#pragma clang loop unroll_count(4)
    for (int j = 0; j < 16; j++) {
      const int h = g * 16 + j;
      t[j] = aie::zeros<float, 16>();
      if (h >= CHUNK_HEADS)
        continue;
      accf s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
      const float *restrict p = xf + h * HEAD;
#pragma unroll
      for (int i = 0; i < VECS; i += 2) {
        const v32f v0 = aie::load_v<32>(p + i * 32), v1 = aie::load_v<32>(p + i * 32 + 32);
        s0 = aie::mac(s0, v0, v0);
        s1 = aie::mac(s1, v1, v1);
      }
      const v32f t32 = aie::add(s0.to_vector<float>(), s1.to_vector<float>());
      t[j] = aie::add(t32.extract<16>(0), t32.extract<16>(1));
    }
#pragma unroll
    for (int w = 8; w >= 1; w /= 2)
#pragma unroll
      for (int j = 0; j < w; j++)
        t[j] = merge(t[2 * j], t[2 * j + 1]);
    v16f m = aie::mul(t[0], 4.0f / HEAD)  /* xf = x / 2 */.to_vector<float>();
    m = aie::add(m, aie::broadcast<float, 16>(EPS));
    const v16f half = aie::mul(m, 0.5f).to_vector<float>();
    v16f y = aie::sub(aie::broadcast<int32, 16>(0x5f3759df), aie::downshift(m.cast_to<int32>(), 1)).cast_to<float>();
    for (int k = 0; k < 3; k++) {
      const v16f a = aie::mul(y, y).to_vector<float>();
      const v16f b = aie::mul(half, a).to_vector<float>();
      const v16f c = aie::sub(aie::broadcast<float, 16>(1.5f), b);
      y = aie::mul(y, c).to_vector<float>();
    }
    aie::store_v(sc + g * 16, y);
  }
  // y = (xf wf s) zh (1 + tanh(zh)), zh = zf = z / 2, xf wf = x w: one head a trip (VECS vectors), two vectors (72 B) a push
  static_assert(VECS % 2 == 0);
  v64mxint8_ebs32_unaligned *py = (v64mxint8_ebs32_unaligned *)y;
  fifo_state_t fs;
  fifo_st_reset(fs);
  const float *restrict ps = sc, *restrict px = xf, *restrict pz = zf, *restrict pw = wf;
  // The pushes of head h - 1 are in the body of head h: no dependence, so they overlap the math.
  auto head = [&](v32f *yv) __attribute__((always_inline)) {
    const float sh = *ps++;
#pragma unroll
    for (int i = 0; i < VECS; i++) {
      const v32f zh = aie::load_v<32>(pz);
      const aie::vector<bf16, 32> t(::tanh((v32accfloat)accf(zh)));
      accf tf;
      tf.from_vector(t);
      const v32f xw = aie::mul(aie::load_v<32>(px), aie::load_v<32>(pw)).to_vector<float>();
      const v32f q = aie::mul(aie::mul(xw, sh).to_vector<float>(), zh).to_vector<float>();
      yv[i] = aie::mac(accf(q), q, tf.to_vector<float>()).to_vector<float>();
      pz += 32;
      px += 32;
      pw += 32;
    }
  };
  v32f yp[VECS];
  head(yp);
#pragma clang loop min_iteration_count(CHUNK_HEADS - 1)
  for (int h = 1; h < CHUNK_HEADS; h++) {
    v32f yv[VECS];
    head(yv);
#pragma unroll
    for (int i = 0; i < VECS; i += 2)
      fifo_st_push_conv_v64mxint8_ebs32(py, (v64accfloat)aie::accum<accfloat, 64>(aie::concat(yp[i], yp[i + 1])), fs);
#pragma unroll
    for (int i = 0; i < VECS; i++)
      yp[i] = yv[i];
  }
#pragma unroll
  for (int i = 0; i < VECS; i += 2)
    fifo_st_push_conv_v64mxint8_ebs32(py, (v64accfloat)aie::accum<accfloat, 64>(aie::concat(yp[i], yp[i + 1])), fs);
  fifo_st_flush(py, fs);
}

} // namespace rms_gated_mxint8

// Trace sync points (make trace): Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// p[0 .. n) = 0. The core calls it one time for its ping-pong words.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The w of a launch (HEAD bf16): as fp32 2 w CHUNK_HEADS times into wf. Then the identity of the dequant.
extern "C" void rms_gated_mxint8_take_w(const bfloat16 *restrict w_in, float *restrict wf, int8_t *ident) {
  using namespace rms_gated_mxint8;
  for (int h = 0; h < CHUNK_HEADS; h++)
    for (int i = 0; i < HEAD; i += 32)
      aie::store_v(wf + h * HEAD + i, aie::mul(aie::load_v<32>(w_in + i), bf16(2.0f)).to_vector<float>());
  load_identity(ident);
}

/// The next chunk: x, z and y of the slots in pp (PP_IDX_X, _Z, _Y), then flip each slot. xf, zf: L1 scratch.
extern "C" void rms_gated_mxint8_chunk(int8_t *x0, int8_t *x1, int8_t *z0, int8_t *z1, int8_t *y0, int8_t *y1,
                                       float *wf, float *xf, float *zf, int32_t *pp) {
  using namespace rms_gated_mxint8;
  const int8_t *x = pp[PP_IDX_X] ? x1 : x0;
  const int8_t *z = pp[PP_IDX_Z] ? z1 : z0;
  pp[PP_IDX_X] ^= 1;
  int8_t *y = pp[PP_IDX_Y] ? y1 : y0;
  pp[PP_IDX_Z] ^= 1;
  pp[PP_IDX_Y] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  gate_chunk(x, z, wf, xf, zf, y);
  trace_sync1();
}
