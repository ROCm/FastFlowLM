//===- rms_gated_mxint8.cc - rms_gated with MXINT8 x, z and y, one core of the design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_gated_mxint8_design.py) does all the locks. Each launch: rms_gated_mxint8_take_w
// one time (w as fp32 CHUNK_HEADS times, the identity matrix of the dequant), then rms_gated_mxint8_chunk
// for each chunk. x and z come as MXINT8 [E][32 int8] blocks; an identity MX MMAC makes them fp32 (exact,
// as moe_combine_mxint8). y goes out on the core stream: put_ms_v32mxint8_ebs32 makes the 33 B blocks.
// Each fp32 step is one vector op (RNE; a mac is one fused rounding), so the test models it bit for bit.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "rms_gated_mxint8_params.hpp"

/// xs + gate loop in hand asm (kernel/asm/rgm_gate.s from gen_rgm_gate_asm.py): for n vectors,
/// put MXINT8(((x w) s) z r) on the core stream; the same fp32 steps as the C loop (RGM_GATE_C).
extern "C" void rgm_gate_asm(const float *x, const float *z, const float *w, const float *s, const float *tab,
                             int32_t n);

namespace rms_gated_mxint8 {

using bf16 = bfloat16;
using v32f = aie::vector<float, 32>;
using v64f = aie::vector<float, 64>;
using v16f = aie::vector<float, 16>;
using accf = aie::accum<accfloat, 32>;

// The gate as rms_gated: VEXP2 takes its input biased by EXP2_BIAS; the input is clamped to +-EXP2_CLAMP.
constexpr float EXP2_BIAS = 895.001f;
constexpr float EXP2_CLAMP = 64.0f;
constexpr float LOG2E = 1.44269504f;
constexpr int32_t RCP_MAGIC = 0x7EF311C7; // seed of 1 / d
constexpr int VECS = HEAD / 32;           // vectors of a head
constexpr int NVEC = CHUNK_LEN / 32;      // vectors of a chunk
constexpr int UNITS = CHUNK_LEN / 128;    // dequant units of a chunk (4 blocks, 132 B)
constexpr int GROUPS = (CHUNK_HEADS + 15) / 16;

/// The identity MX matrix (B of the MMAC), as moe_combine_mxint8: column c has m = 64 at k = c, E = 127
/// in its own block (c / 32). Unit j (132 B): columns 2j, 2j + 1.
__attribute__((noinline)) void load_identity(int8_t *restrict id) {
  for (int i = 0; i < ID_BYTES / 4; ++i)
    ((int32_t *)id)[i] = 0;
  for (int c = 0; c < 64; ++c) {
    int8_t *col = id + (c / 2) * 132 + (c % 2) * 66 + (c / 32) * 33;
    col[0] = 127;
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

/// 4 MX blocks (132 B, 4 B aligned).
static inline v128mxint8 load_unit(const int8_t *p) {
  v128mxint8_ebs32_unaligned *restrict pA = (v128mxint8_ebs32_unaligned *)p;
  fifo_state_t f;
  addr_t cnt = 0;
  fifo_ld_reset(pA, f);
  return fifo_ld_pop_2d_byte(pA, f, 0, 0, cnt, 0);
}

/// 64 MX values as fp32 (the identity MMAC in the matrix register).
static inline v64f dequant(v64mxint8 a) {
  aie::accum<accfloat, 64> yf(mac_conf(a, v64accfloat{}, 1));
  return yf.to_vector<float>();
}

#ifndef GATE_N
#define GATE_N 4
#endif

/// 16 partial-sum vectors (16 lanes each) -> lane h = the sum of vector h. Adjacent pairs at each level.
static inline v16f merge(v16f a, v16f b) {
  const v32f ab = aie::concat(a, b);
  return aie::add(aie::filter_even(ab, 1), aie::filter_odd(ab, 1));
}

__attribute__((noinline)) void gate_chunk(const int8_t *restrict x, const int8_t *restrict z,
                                          const float *restrict wf, float *restrict xf, float *restrict zf) {
  // x and z as fp32: the next 132 B pop ahead of the MMACs (two fifo states), as the stage 0 dequant bench
#pragma clang loop unroll(disable)
  for (int t = 0; t < 2; t++) {
    const int8_t *src = t ? z : x;
    float *dst = t ? zf : xf;
    v128mxint8 an[2];
    v128mxint8_ebs32_unaligned *restrict pA = (v128mxint8_ebs32_unaligned *)src;
    fifo_state_t f;
    fifo_ld_reset(pA, f);
    an[0] = fifo_ld_pop(pA, f);
#pragma clang loop unroll(full)
    for (int u = 0; u < UNITS; u++) {
      if (u + 1 < UNITS)
        an[(u + 1) & 1] = fifo_ld_pop(pA, f);
      aie::store_v(dst + u * 128, dequant(extract_v64mxint8(an[u & 1], 0)));
      aie::store_v(dst + u * 128 + 64, dequant(extract_v64mxint8(an[u & 1], 1)));
    }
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
    v16f m = aie::mul(t[0], 1.0f / HEAD).to_vector<float>();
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
#ifndef RGM_GATE_C
  static_assert(NVEC >= 4, "rgm_gate_asm: 3 vectors are in its prologue and epilogue");
  // tab: bias, hi, lo, magic, one (128 B each); sv: the scale of each vector
  alignas(128) float tab[5 * 32];
  alignas(64) float sv[NVEC];
  aie::store_v(tab, aie::broadcast<float, 32>(EXP2_BIAS));
  aie::store_v(tab + 32, aie::broadcast<float, 32>(EXP2_BIAS + EXP2_CLAMP));
  aie::store_v(tab + 64, aie::broadcast<float, 32>(EXP2_BIAS - EXP2_CLAMP));
  aie::store_v((int32_t *)(tab + 96), aie::broadcast<int32, 32>(RCP_MAGIC));
  aie::store_v(tab + 128, aie::broadcast<float, 32>(1.0f));
  if constexpr (VECS == 4 && CHUNK_HEADS % 16 == 0) {
    // sv = each s VECS times: two interleaves of sc with itself (no scalar stores)
    for (int g = 0; g < GROUPS; g++) {
      const v16f a = aie::load_v<16>(sc + g * 16);
      const auto [lo, hi] = aie::interleave_zip(a, a, 1);
      const auto [l0, l1] = aie::interleave_zip(lo, lo, 1);
      const auto [h0, h1] = aie::interleave_zip(hi, hi, 1);
      aie::store_v(sv + g * 64, l0);
      aie::store_v(sv + g * 64 + 16, l1);
      aie::store_v(sv + g * 64 + 32, h0);
      aie::store_v(sv + g * 64 + 48, h1);
    }
  } else {
    for (int h = 0; h < CHUNK_HEADS; h++)
      for (int j = 0; j < VECS; j++)
        sv[h * VECS + j] = sc[h];
  }
  rgm_gate_asm(xf, zf, wf, sv, tab, NVEC);
#else
  // xf = (x w) s
  for (int h = 0; h < CHUNK_HEADS; h++) {
    const float sh = sc[h];
#pragma unroll
    for (int i = 0; i < HEAD; i += 32) {
      const v32f xw = aie::mul(aie::load_v<32>(xf + h * HEAD + i), aie::load_v<32>(wf + h * HEAD + i)).to_vector<float>();
      aie::store_v(xf + h * HEAD + i, aie::mul(xw, sh).to_vector<float>());
    }
  }
  // y = (xs z) r, r = 1 / (1 + exp2(-z log2e)) by the magic seed and 2 Newton steps.
  const v32f one = aie::broadcast<float, 32>(1.0f);
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>(RCP_MAGIC);
  // The stream put is a barrier for the scheduler: compute GATE_N vectors, then put them.
#ifdef GATE_NOUNROLL
#pragma clang loop unroll(disable)
#endif
  for (int v = 0; v < NVEC; v += GATE_N) {
    v32f y[GATE_N];
#pragma unroll
    for (int p = 0; p < GATE_N; p++) {
      const v32f zf_ = aie::load_v<32>(zf + (v + p) * 32);
      v32f t = aie::mac(accf(aie::broadcast<float, 32>(EXP2_BIAS)), zf_, -LOG2E).to_vector<float>();
      t = aie::max(aie::min(t, EXP2_BIAS + EXP2_CLAMP), EXP2_BIAS - EXP2_CLAMP);
      const accf e(::exp2_bf20_hw((v32accfloat)accf(t)));
      const v32f d = aie::add(e.to_vector<float>(), one);
      const v32f r0 = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
      // vmac.f / vmsc.f are fused: one rounding of a*b+c (HW run: separate mul+add is 1 ulp off at rare inputs)
      const v32f c1 = aie::msc(accf(one), d, r0).to_vector<float>();
      const v32f c2 = aie::mul(c1, c1).to_vector<float>();
      const v32f r1 = aie::mac(accf(r0), r0, c1).to_vector<float>();
      const v32f r = aie::mac(accf(r1), r1, c2).to_vector<float>();
      const v32f q = aie::mul(aie::load_v<32>(xf + (v + p) * 32), zf_).to_vector<float>();
      y[p] = aie::mul(q, r).to_vector<float>();
    }
#pragma unroll
    for (int p = 0; p < GATE_N; p++)
      put_ms_v32mxint8_ebs32((v32accfloat)accf(y[p]), 0);
  }
#endif
}

} // namespace rms_gated_mxint8

/// p[0 .. n) = 0. The core calls it one time for its ping-pong words.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The w of a launch (HEAD bf16): as fp32 CHUNK_HEADS times into wf. Then the identity of the dequant.
extern "C" void rms_gated_mxint8_take_w(const bfloat16 *restrict w_in, float *restrict wf, int8_t *ident) {
  using namespace rms_gated_mxint8;
  for (int h = 0; h < CHUNK_HEADS; h++)
    for (int i = 0; i < HEAD; i += 32)
      aie::store_v(wf + h * HEAD + i, aie::mul(aie::load_v<32>(w_in + i), bf16(1.0f)).to_vector<float>());
  load_identity(ident);
}

/// The next chunk: x and z of the slots in pp (PP_IDX_X, PP_IDX_Z), then flip each slot. xf is L1 scratch.
extern "C" void rms_gated_mxint8_chunk(int8_t *x0, int8_t *x1, int8_t *z0, int8_t *z1, float *wf, float *xf,
                                       float *zf, int32_t *pp) {
  using namespace rms_gated_mxint8;
  const int8_t *x = pp[PP_IDX_X] ? x1 : x0;
  const int8_t *z = pp[PP_IDX_Z] ? z1 : z0;
  pp[PP_IDX_X] ^= 1;
  pp[PP_IDX_Z] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  gate_chunk(x, z, wf, xf, zf);
}
