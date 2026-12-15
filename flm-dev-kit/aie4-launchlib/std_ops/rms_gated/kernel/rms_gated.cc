//===- rms_gated.cc - the gated norm, one core of rms_gated -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_gated_design.py) does all the locks. In each launch it calls
// rms_gated_take_w one time (w comes on its own channel), then
// rms_gated_chunk one time for each chunk (CHUNK_HEADS heads). The numbers
// come from rms_gated_params.hpp, which rms_gated_design.py --header makes
// (read-only).
//
// y = bf16(x w s silu(z)), s = 1 / rms(x) of the head; sum of squares in fp32.
// silu(z) = z / (1 + e), e = exp(-z): the AIE4 has a vector exp2 (VEXP2.fp32,
// bf20: about 12 bits) and no vector reciprocal. 1 / d comes from a bit-trick seed
// and two Newton steps (the second from c1^2: a shorter dependency chain).
// One pass over each chunk for the scales (C), then the gate loop: the hand asm leaf
// rg_gate_asm (asm/rms_gated_gate.s, a modulo schedule, 14 cycles a vector, any vector
// count >= ASM_MIN_VECS), or the fused C loop (20.5 cycles a vector: Peano does not
// overlap its trips) for a smaller chunk or with -DRG_GATE_C. Both do the same operations
// in the same order.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "rms_gated_params.hpp"

/// The gate loop over n vectors of 32 (asm/rms_gated_gate.s). tab (128 B aligned): 5 constant vectors
/// (bias, hi, lo, magic, one), then a ring of n fp32 vectors; s: the scale of each vector.
extern "C" void rg_gate_asm(bfloat16 *y, const bfloat16 *x, const bfloat16 *z, const bfloat16 *w, const float *s,
                            float *tab, int32_t n);

namespace rms_gated {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using vf = aie::vector<float, 32>;
using accf = aie::accum<accfloat, 32>;

// VEXP2 takes its input biased by EXP2_BIAS (as gdn_decode). The input is clamped
// to +-EXP2_CLAMP: e = 2^-64 .. 2^64 (silu is 0 for z > 44 and z < -44 in the limit).
constexpr float EXP2_BIAS = 895.001f;
constexpr float EXP2_CLAMP = 64.0f;
constexpr float LOG2E = 1.44269504f;
constexpr int32_t RCP_MAGIC = 0x7EF311C7; // seed of 1 / d: relative error < 5 %

// Heads whose sums of squares are in flight together (independent chains)
constexpr int GROUP = CHUNK_HEADS % 4 == 0 ? 4 : CHUNK_HEADS % 2 == 0 ? 2 : 1;
constexpr int VECS = HEAD / 32;      // vectors of a head
constexpr int NVEC = CHUNK_LEN / 32; // vectors of a chunk
constexpr int ASM_MIN_VECS = 4;      // rg_gate_asm: 3 iterations are in its prologue and epilogue
#ifdef RG_GATE_C
constexpr bool GATE_ASM = false;
#else
constexpr bool GATE_ASM = NVEC >= ASM_MIN_VECS;
#endif
static_assert(TAB_LEN == 6 * 32 + CHUNK_LEN, "tab: 128 B to align it, 5 constant vectors, a ring of NVEC vectors");

/// y = bf16(x w s silu(z)) over a chunk, s = 1 / rms(x of the head). tab: scratch of rg_gate_asm.
__attribute__((noinline)) void gate_chunk(bf16 *restrict y, const bf16 *restrict x, const bf16 *restrict z,
                                          const bf16 *restrict w, float *restrict tab) {
  alignas(32) float s[NVEC]; // the scale of each vector (VECS vectors a head)
  // The scale of each head: GROUP heads at a time.
#pragma clang loop min_iteration_count(CHUNK_HEADS / GROUP)
  for (int h0 = 0; h0 < CHUNK_HEADS; h0 += GROUP) {
    accf a[GROUP], b[GROUP];
#pragma unroll
    for (int g = 0; g < GROUP; g++) {
      a[g] = aie::zeros<accfloat, 32>();
      b[g] = aie::zeros<accfloat, 32>();
      const bf16 *xh = x + (h0 + g) * HEAD;
#pragma unroll
      for (int i = 0; i + 64 <= HEAD; i += 64) {
        const v32bf v0 = aie::load_v<32>(xh + i), v1 = aie::load_v<32>(xh + i + 32);
        a[g] = aie::mac(a[g], v0, v0);
        b[g] = aie::mac(b[g], v1, v1);
      }
      if (HEAD % 64) { // an odd count of vectors: the last one
        const v32bf v0 = aie::load_v<32>(xh + HEAD - 32);
        a[g] = aie::mac(a[g], v0, v0);
      }
    }
#pragma unroll
    for (int g = 0; g < GROUP; g++) {
      const float sumsq = aie::reduce_add(aie::add(a[g].to_vector<float>(), b[g].to_vector<float>()));
      const float sc = aie::invsqrt(sumsq * (1.0f / HEAD) + EPS);
#pragma unroll
      for (int j = 0; j < VECS; j++)
        s[(h0 + g) * VECS + j] = sc;
    }
  }

  if (GATE_ASM) {
    aie::store_v(tab, aie::broadcast<float, 32>(EXP2_BIAS));
    aie::store_v(tab + 32, aie::broadcast<float, 32>(EXP2_BIAS + EXP2_CLAMP));
    aie::store_v(tab + 64, aie::broadcast<float, 32>(EXP2_BIAS - EXP2_CLAMP));
    aie::store_v(reinterpret_cast<int32_t *>(tab + 96), aie::broadcast<int32_t, 32>(RCP_MAGIC));
    aie::store_v(tab + 128, aie::broadcast<float, 32>(1.0f));
    rg_gate_asm(y, x, z, w, s, tab, NVEC);
    return;
  }
  const accf one(aie::broadcast<float, 32>(1.0f)), bias(aie::broadcast<float, 32>(EXP2_BIAS));
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>(RCP_MAGIC);
#pragma clang loop min_iteration_count(CHUNK_HEADS)
  for (int hd = 0; hd < CHUNK_HEADS; hd++) {
    const float sh = s[hd * VECS];
    const bf16 *xp = x + hd * HEAD, *zp = z + hd * HEAD, *wp = w + hd * HEAD;
    bf16 *yp = y + hd * HEAD;
#pragma unroll
    for (int j = 0; j < VECS; j++) {
      const vf zf = aie::mul(aie::load_v<32>(zp + j * 32), bf16(1.0f)).to_vector<float>();
      // e = exp(-z)
      vf t = aie::mac(bias, zf, -LOG2E).to_vector<float>();
      t = aie::max(aie::min(t, EXP2_BIAS + EXP2_CLAMP), EXP2_BIAS - EXP2_CLAMP);
      const accf e(::exp2_bf20_hw((v32accfloat)accf(t)));
      // r = 1 / (1 + e)
      const vf d = aie::add(e, one).to_vector<float>();
      const vf r0 = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
      // Two Newton steps: c1 = 1 - d r0, r1 = r0 (1 + c1); 1 - d r1 = c1^2, r2 = r1 (1 + c1^2)
      const vf c1 = aie::msc(one, d, r0).to_vector<float>();
      const vf c2 = aie::mul(c1, c1).to_vector<float>();
      const vf r1 = aie::mac(accf(r0), r0, c1).to_vector<float>();
      const vf r = aie::mac(accf(r1), r1, c2).to_vector<float>();
      // y = (x w) s z r
      const vf xw = aie::mul(aie::load_v<32>(xp + j * 32), aie::load_v<32>(wp + j * 32)).to_vector<float>();
      const vf q = aie::mul(aie::mul(xw, sh).to_vector<float>(), zf).to_vector<float>();
      aie::store_v(yp + j * 32, aie::mul(q, r).to_vector<bf16>());
    }
  }
}

} // namespace rms_gated

// Trace sync points (make trace): Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// p[0 .. n) = 0. The core calls it one time for its ping-pong words.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The w of a launch (HEAD bf16): copy it CHUNK_HEADS times into the w chunk.
extern "C" void rms_gated_take_w(const bfloat16 *restrict w_in, bfloat16 *restrict w) {
  for (int h = 0; h < rms_gated::CHUNK_HEADS; h++)
    for (int i = 0; i < rms_gated::HEAD; i += 32)
      aie::store_v(w + h * rms_gated::HEAD + i, aie::load_v<32>(w_in + i));
}

/// The next chunk: x, z and y of the slots in pp (PP_IDX_X, PP_IDX_Z,
/// PP_IDX_Y). Then flip each slot. tab: the scratch of the gate loop (used from its first 128 B boundary).
extern "C" void rms_gated_chunk(bfloat16 *x0, bfloat16 *x1, bfloat16 *z0, bfloat16 *z1, bfloat16 *y0,
                               bfloat16 *y1, bfloat16 *w, float *tab, int32_t *pp) {
  const bfloat16 *x = pp[rms_gated::PP_IDX_X] ? x1 : x0;
  const bfloat16 *z = pp[rms_gated::PP_IDX_Z] ? z1 : z0;
  bfloat16 *y = pp[rms_gated::PP_IDX_Y] ? y1 : y0;
  pp[rms_gated::PP_IDX_X] ^= 1;
  pp[rms_gated::PP_IDX_Z] ^= 1;
  pp[rms_gated::PP_IDX_Y] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_gated::gate_chunk(y, x, z, w, reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(tab) + 127) & ~uintptr_t(127)));
  trace_sync1();
}
