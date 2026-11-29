//===- rms_gated_mxint8.cc - rms_gated with MX36 x, z and y, one core of the design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_gated_mxint8_design.py) does all the locks. Once before the forever loop:
// rms_gated_mxint8_init zeros pp and stages the E = 126 MX identity matrix. Each launch:
// rms_gated_mxint8_take_w copies w CHUNK_HEADS times into wb; rms_gated_mxint8_chunk decodes x and z
// into bf16 xb = x / 2 and zb = z / 2 (exact: int8 has 7 bits), computes sc = 2 / rms(x) per head,
// and runs rgm_gate_asm (4.0 cycles/vector at the fp32 FMA slot bound, pushing MX36 into L1 y).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie4_mx.hpp"
#include "rms_gated_mxint8_params.hpp"

extern "C" void rgm_deq_xz_asm(const int8_t *x, const int8_t *z, bfloat16 *xb, bfloat16 *zb, int32_t units);
extern "C" void rgm_gate_asm(const bfloat16 *xb, const bfloat16 *zb, int8_t *y, const bfloat16 *wb,
                             const float *sc, int32_t nvec);

namespace rms_gated_mxint8 {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v64bf = aie::vector<bf16, 64>;
using v32f = aie::vector<float, 32>;
using v16f = aie::vector<float, 16>;
using accf = aie::accum<accfloat, 32>;

static_assert(ID_BYTES == aie4_common::MX_IDENTITY_BYTES, "MX identity size");
static_assert(HEAD % 64 == 0, "HEAD must be a multiple of 64 (even VECS)");

constexpr int VECS = HEAD / 32;           // 32-lane vectors of a head (always even)
constexpr int PAIRS = VECS / 2;           // 64-lane pairs of a head
constexpr int NVEC = CHUNK_LEN / 32;      // 32-lane vectors of a chunk
constexpr int UNITS = CHUNK_LEN / 128;    // dequant units of a chunk (4 x 36 B)
constexpr int GROUPS = (CHUNK_HEADS + 15) / 16;
constexpr bool DEQ_ASM = UNITS >= 6 && UNITS % 2 == 0;
constexpr bool GATE_ASM = NVEC >= 24 && NVEC % 4 == 0;

static inline v64bf dequant_bf16(v64mxint8_ebs8 a) {
  aie::accum<accfloat, 64> yf(mac_conf(a, v64accfloat{}, 1));
  return yf.to_vector<bf16>();
}

static inline v16f merge(v16f a, v16f b) {
  const v32f ab = aie::concat(a, b);
  return aie::add(aie::filter_even(ab, 1), aie::filter_odd(ab, 1));
}

__attribute__((noinline)) void gate_chunk(const int8_t *restrict x, const int8_t *restrict z,
                                          const bf16 *restrict wb, bf16 *restrict xb, bf16 *restrict zb,
                                          int8_t *restrict y) {
  if constexpr (DEQ_ASM) {
    rgm_deq_xz_asm(x, z, xb, zb, UNITS);
  } else {
    for (int u = 0; u < UNITS; u++) {
      v128mxint8_ebs8_unaligned *restrict pa = (v128mxint8_ebs8_unaligned *)(x + u * 144);
      v128mxint8_ebs8_unaligned *restrict pb = (v128mxint8_ebs8_unaligned *)(z + u * 144);
      fifo_state_t fa, fb;
      addr_t ca = 0, cb = 0;
      fifo_ld_reset(pa, fa);
      fifo_ld_reset(pb, fb);
      const v128mxint8_ebs8 a = fifo_ld_pop_2d_byte(pa, fa, 0, 0, ca, 0);
      const v128mxint8_ebs8 b = fifo_ld_pop_2d_byte(pb, fb, 0, 0, cb, 0);
      aie::store_v(xb + u * 128, dequant_bf16(extract_v64mxint8_ebs8(a, 0)));
      aie::store_v(xb + u * 128 + 64, dequant_bf16(extract_v64mxint8_ebs8(a, 1)));
      aie::store_v(zb + u * 128, dequant_bf16(extract_v64mxint8_ebs8(b, 0)));
      aie::store_v(zb + u * 128 + 64, dequant_bf16(extract_v64mxint8_ebs8(b, 1)));
    }
  }

  // sc = 2 / rms(x) = 2 / sqrt(4 / HEAD * sum(xb^2) + EPS), one float per 32-lane vector.
  alignas(128) float sc[GROUPS * 16 * VECS];
  for (int g = 0; g < GROUPS; g++) {
    v16f q4[4];
    for (int q = 0; q < 4; q++) {
      v16f t4[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int hd = g * 16 + q * 4 + k;
        if (hd >= CHUNK_HEADS) {
          t4[k] = aie::zeros<float, 16>();
        } else {
          const bf16 *restrict xh = xb + hd * HEAD;
          accf s0 = aie::mul_square(aie::load_v<32>(xh));
#pragma unroll
          for (int i = 1; i < VECS; i++)
            s0 = aie::mac_square(s0, aie::load_v<32>(xh + i * 32));
          const v32f s32 = s0.to_vector<float>();
          t4[k] = aie::add(s32.extract<16>(0), s32.extract<16>(1));
        }
      }
      q4[q] = merge(merge(t4[0], t4[1]), merge(t4[2], t4[3]));
    }
    const v16f t0 = merge(merge(q4[0], q4[1]), merge(q4[2], q4[3]));

    aie::accum<accfloat, 16> ma(aie::broadcast<float, 16>(EPS));
    ma = aie::mac(ma, t0, 4.0f / HEAD);
    const v16f m = ma.to_vector<float>();
    const v16f half = aie::mul(m, 0.5f).to_vector<float>();
    v16f r = aie::sub(aie::broadcast<int32, 16>(0x5f3759df), aie::downshift(m.cast_to<int32>(), 1)).cast_to<float>();
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const v16f a = aie::mul(r, r).to_vector<float>();
      const v16f b = aie::mul(half, a).to_vector<float>();
      const v16f c = aie::sub(aie::broadcast<float, 16>(1.5f), b);
      r = aie::mul(r, c).to_vector<float>();
    }
    r = aie::mul(r, 2.0f).to_vector<float>();
    if constexpr (VECS == 2) {
      const auto p1 = aie::interleave_zip(r, r, 1);
      aie::store_v(sc + g * 32, p1.first);
      aie::store_v(sc + g * 32 + 16, p1.second);
    } else if constexpr (VECS == 4) {
      const auto p1 = aie::interleave_zip(r, r, 1);
      const auto q0 = aie::interleave_zip(p1.first, p1.first, 1);
      const auto q1 = aie::interleave_zip(p1.second, p1.second, 1);
      aie::store_v(sc + g * 64, q0.first);
      aie::store_v(sc + g * 64 + 16, q0.second);
      aie::store_v(sc + g * 64 + 32, q1.first);
      aie::store_v(sc + g * 64 + 48, q1.second);
    } else {
      alignas(64) float tmp[16];
      aie::store_v(tmp, r);
      for (int j = 0; j < 16; j++)
        for (int v = 0; v < VECS; v++)
          sc[(g * 16 + j) * VECS + v] = tmp[j];
    }
  }

  if constexpr (GATE_ASM) {
    rgm_gate_asm(xb, zb, y, wb, sc, NVEC);
    return;
  }

  v64mxint8_ebs32_unaligned *py = (v64mxint8_ebs32_unaligned *)y;
  fifo_state_t fs;
  fifo_st_reset(fs);
  auto head = [&](int hd, v32f *yv) __attribute__((always_inline)) {
    const float sh = sc[hd * VECS];
#pragma unroll
    for (int i = 0; i < VECS; i++) {
      const int at = hd * HEAD + i * 32;
      accf zfa;
      zfa.from_vector(aie::load_v<32>(zb + at));
      const v32f zh = zfa.to_vector<float>();
      const v32bf t(::tanh((v32accfloat)zfa));
      accf tf;
      tf.from_vector(t);
      const v32f xw = aie::mul(aie::load_v<32>(xb + at), aie::load_v<32>(wb + at)).to_vector<float>();
      const v32f q = aie::mul(aie::mul(xw, sh).to_vector<float>(), zh).to_vector<float>();
      yv[i] = aie::mac(accf(q), q, tf.to_vector<float>()).to_vector<float>();
    }
  };
  v32f yp[VECS];
  head(0, yp);
  for (int hd = 1; hd < CHUNK_HEADS; hd++) {
    v32f yv[VECS];
    head(hd, yv);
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

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" void rms_gated_mxint8_init(int32_t *pp, int32_t n, int8_t *ident) {
  for (int32_t i = 0; i < n; i++)
    pp[i] = 0;
  aie4_common::mx_load_identity(ident, 126);
}

extern "C" void rms_gated_mxint8_take_w(const bfloat16 *restrict w_in, bfloat16 *restrict wb) {
  using namespace rms_gated_mxint8;
  for (int h = 0; h < CHUNK_HEADS; h++)
    for (int i = 0; i < HEAD; i += 32)
      aie::store_v(wb + h * HEAD + i, aie::load_v<32>(w_in + i));
}

extern "C" void rms_gated_mxint8_chunk(int8_t *x0, int8_t *x1, int8_t *z0, int8_t *z1, int8_t *y0, int8_t *y1,
                                       bfloat16 *wb, bfloat16 *xb, bfloat16 *zb, int32_t *pp) {
  using namespace rms_gated_mxint8;
  const int8_t *x = pp[PP_IDX_X] ? x1 : x0;
  const int8_t *z = pp[PP_IDX_Z] ? z1 : z0;
  int8_t *y = pp[PP_IDX_Y] ? y1 : y0;
  pp[PP_IDX_X] ^= 1;
  pp[PP_IDX_Z] ^= 1;
  pp[PP_IDX_Y] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  gate_chunk(x, z, wb, xb, zb, y);
  trace_sync1();
}
