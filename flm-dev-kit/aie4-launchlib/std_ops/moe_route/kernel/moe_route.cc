//===- moe_route.cc - moe_route, one core of the moe_route design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/moe_route_design.py) does all the locks. It calls
// moe_route_block one time for each block of BLOCK_ROWS rows. The numbers
// come from moe_route_params.hpp, which moe_route_design.py --header makes
// (read-only).
//
// Layout. The core DMA writes the in block as [word pair][row][2 words]: the
// 32-bit word p of row r holds the experts 2p, 2p + 1 (two bf16). The block
// is a stream of ELEMS = 2 WORD_PAIRS vectors of VLANES = 64 bf16 lanes. Element
// t = 2 pair + b has the rows 16 b .. 16 b + 15, 4 lanes for each row: lane
// 4 r + q has the expert 4 pair + q of the row (q = 0..3). Each row has 4
// virtual lanes, one for each residue of the expert mod 4.
//
// Top TOP_K of each virtual lane: TOP_K levels, each one a pass of an
// insertion network over the stream, the highest expert first. A level keeps
// the largest value it has seen (and its expert) in vector registers (one
// state for b = 0, one for b = 1), and puts the values that it drops (with
// their experts) back into the stream (values: the other one of two buffers; experts: in place). On ties the later vector
// (the lower expert) goes up, so each list is sorted by (value down, expert
// up). Then a bitonic merge of the 4 lists of each row (the order of ties:
// the lower expert first), the softmax of the TOP_K values, and the out
// block as [word pair][row][2 words], which the core DMA writes out as
// [row][word].
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "moe_route_params.hpp"

namespace {

using namespace moe_route;
using bf16 = bfloat16;
using vb = aie::vector<bf16, VLANES>;      // value, a virtual lane each
using vi = aie::vector<int16_t, VLANES>;   // expert
using kv = aie::vector<int32_t, BLOCK_ROWS>; // key, a row each
using hf = aie::vector<float, BLOCK_ROWS>;
using accf = aie::accum<accfloat, BLOCK_ROWS>;

static_assert(VLANES == 64 && BLOCK_ROWS == 32 && LANES_PER_ROW == 4, "bf16 vectors of 64 lanes (1024 bits), 4 lanes a row");
static_assert(ELEMS == 2 * WORD_PAIRS, "two vectors (rows 0..15, 16..31) for each word pair");
static_assert((TOP_K & (TOP_K - 1)) == 0 && TOP_K >= 2, "bitonic merge takes a power-of-2 TOP_K");
static_assert(LANES_PER_ROW * TOP_K * sizeof(kv) <= ELEMS * VLANES * sizeof(int16_t), "keys fit in dead ti scratch");

// One level over WORD_PAIRS word pairs in hand asm (kernel/asm/moe_route_level.s, 4 cycles an element, the M slot is the
// bound): the elements xs / xis in, from the LAST one down; the dropped ones go to xo / xio; the level state to
// v_out[2], at_out[2]. trips = WORD_PAIRS / 2.
extern "C" void moe_route_level(const bf16 *xs, const int16_t *xis, bf16 *xo, int16_t *xio, vb *v_out, vi *at_out,
                                int32_t trips);
static_assert(WORD_PAIRS % 2 == 0 && WORD_PAIRS / 2 > 2, "the asm level does 2 word pairs in a loop trip");
constexpr int LAST = (ELEMS - 1) * VLANES; // the last element of a stream

void route_block(const bf16 *in, int32_t *out, bf16 *tx0, bf16 *tx1, int16_t *ti, const int16_t *tab) {
  alignas(128) vb vs[TOP_K][2];
  alignas(128) vi as[TOP_K][2];
  moe_route_level(in + LAST, tab + LAST, tx0 + LAST, ti + LAST, vs[0], as[0], WORD_PAIRS / 2);
  // The value stream goes tx0 -> tx1 -> tx0 ...: level k reads the buffer that level k - 1 wrote.
  for (int k = 1; k < TOP_K; k++)
    moe_route_level((k % 2 ? tx0 : tx1) + LAST, ti + LAST, (k % 2 ? tx1 : tx0) + LAST, ti + LAST, vs[k], as[k],
                    WORD_PAIRS / 2);

  // Pack (sort_val, EXPERTS - 1 - expert) into 4 sorted lists of TOP_K keys in dead ti scratch (bank 3).
  kv *keys = (kv *)ti;
  {
    const vb *restrict pvs = &vs[0][0];
    const vi *restrict pas = &as[0][0];
    kv *restrict k0 = keys, *restrict k1 = keys + TOP_K, *restrict k2 = keys + 2 * TOP_K, *restrict k3 = keys + 3 * TOP_K;
    const vi zero16 = aie::zeros<int16_t, VLANES>();
    const vi mask15 = aie::broadcast<int16_t, VLANES>(0x7fff), minus1 = aie::broadcast<int16_t, VLANES>(-1);
    const vi last_expert = aie::broadcast<int16_t, VLANES>(EXPERTS - 1);
#pragma clang loop unroll(disable) min_iteration_count(TOP_K)
    for (int k = 0; k < TOP_K; k++) {
      const vi b0 = pvs[0].cast_to<int16_t>(), b1 = pvs[1].cast_to<int16_t>();
      vi s0 = aie::select(b0, aie::bit_xor(b0, mask15), aie::lt(b0, zero16));
      vi s1 = aie::select(b1, aie::bit_xor(b1, mask15), aie::lt(b1, zero16));
      s0 = aie::select(s0, zero16, aie::eq(s0, minus1));
      s1 = aie::select(s1, zero16, aie::eq(s1, minus1));
      auto [z0, z1] = aie::interleave_zip(aie::sub(last_expert, pas[0]), s0, 1);
      auto [z2, z3] = aie::interleave_zip(aie::sub(last_expert, pas[1]), s1, 1);
      pvs += 2;
      pas += 2;
      const kv p0 = z0.cast_to<int32_t>(), p1 = z1.cast_to<int32_t>();
      const kv p2 = z2.cast_to<int32_t>(), p3 = z3.cast_to<int32_t>();
      const kv e0 = aie::concat(aie::filter_even(p0), aie::filter_even(p1));
      const kv o0 = aie::concat(aie::filter_odd(p0), aie::filter_odd(p1));
      const kv e1 = aie::concat(aie::filter_even(p2), aie::filter_even(p3));
      const kv o1 = aie::concat(aie::filter_odd(p2), aie::filter_odd(p3));
      *k0++ = aie::concat(aie::filter_even(e0), aie::filter_even(e1));
      *k2++ = aie::concat(aie::filter_odd(e0), aie::filter_odd(e1));
      *k1++ = aie::concat(aie::filter_even(o0), aie::filter_even(o1));
      *k3++ = aie::concat(aie::filter_odd(o0), aie::filter_odd(o1));
    }
  }

  // Merge the 4 sorted lists in registers (all keys are distinct because low 16 bits hold distinct experts).
  kv a[TOP_K];
#pragma unroll
  for (int i = 0; i < TOP_K; i++)
    a[i] = keys[i];
  {
    const kv *restrict kb = keys + TOP_K;
#pragma clang loop unroll(disable) min_iteration_count(LANES_PER_ROW - 1)
    for (int q = 1; q < LANES_PER_ROW; q++) {
#pragma unroll
      for (int i = 0; i < TOP_K; i++)
        a[i] = aie::max(a[i], kb[TOP_K - 1 - i]);
      kb += TOP_K;
#pragma unroll
      for (int stage = 0; stage < __builtin_ctz(TOP_K); stage++) {
        const int j = (TOP_K / 2) >> stage;
#pragma unroll
        for (int i = 0; i < TOP_K; i++)
          if (!(i & j)) {
            const kv lo = aie::min(a[i], a[i + j]);
            a[i] = aie::max(a[i], a[i + j]);
            a[i + j] = lo;
          }
      }
    }
#pragma unroll
    for (int i = 0; i < TOP_K; i++)
      keys[i] = a[i];
  }

  // Softmax: e_k = 2^((l_k - l_0) log2 e); 1 / sum by Newton from 1 / TOP_K.
  hf f[TOP_K], e[TOP_K];
  hf sum = aie::zeros<float, BLOCK_ROWS>();
  const kv zero32 = aie::zeros<int32_t, BLOCK_ROWS>();
  const kv hi_mask = aie::broadcast<int32_t, BLOCK_ROWS>((int32_t)0xffff0000u);
  const kv flip31 = aie::broadcast<int32_t, BLOCK_ROWS>(0x7fff0000);
#pragma unroll
  for (int k = 0; k < TOP_K; k++) {
    const kv hi = aie::bit_and(keys[k], hi_mask);
    f[k] = aie::select(hi, aie::bit_xor(hi, flip31), aie::lt(hi, zero32)).cast_to<float>();
  }
  for (int k = 0; k < TOP_K; k++) {
    e[k] = aie::exp2<float>(aie::mul(aie::sub(f[k], f[0]), 1.4426950408889634f).to_vector<float>());
    sum = aie::add(sum, e[k]);
  }
  const hf two = aie::broadcast<float, BLOCK_ROWS>(2.0f);
  hf r = aie::broadcast<float, BLOCK_ROWS>(1.0f / TOP_K);
  for (int it = 0; it < NEWTON_STEPS; ++it) {
    accf t(two);
    r = aie::mul(r, aie::msc(t, sum, r).to_vector<float>()).to_vector<float>();
  }
  // out block [word pair][row][2 words]: expert ids first, then weights.
  const kv last_e = aie::broadcast<int32_t, BLOCK_ROWS>(EXPERTS - 1);
  const kv lo_mask = aie::broadcast<int32_t, BLOCK_ROWS>(0xffff);
#pragma unroll
  for (int k2 = 0; k2 < TOP_K / 2; k2++) {
    const kv i0 = aie::sub(last_e, aie::bit_and(keys[2 * k2], lo_mask));
    const kv i1 = aie::sub(last_e, aie::bit_and(keys[2 * k2 + 1], lo_mask));
    auto [lo, hi_] = aie::interleave_zip(i0, i1, 1);
    aie::store_v(out + k2 * 2 * BLOCK_ROWS, lo);
    aie::store_v(out + k2 * 2 * BLOCK_ROWS + BLOCK_ROWS, hi_);
  }
#pragma unroll
  for (int k2 = 0; k2 < TOP_K / 2; k2++) {
    const kv v0 = aie::mul(e[2 * k2], r).to_vector<float>().cast_to<int32_t>();
    const kv v1 = aie::mul(e[2 * k2 + 1], r).to_vector<float>().cast_to<int32_t>();
    auto [lo, hi_] = aie::interleave_zip(v0, v1, 1);
    aie::store_v(out + (TOP_K / 2 + k2) * 2 * BLOCK_ROWS, lo);
    aie::store_v(out + (TOP_K / 2 + k2) * 2 * BLOCK_ROWS + BLOCK_ROWS, hi_);
  }
}

} // namespace

// Trace sync points (make trace): Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// p[0 .. n) = 0. The core calls it one time for its ping-pong words.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The experts of the elements of level 0: vector 2 pair + b has the expert 4 pair + q in lane 4 r + q.
/// The core calls it one time.
extern "C" void moe_route_init(int16_t *tab) {
  alignas(128) static const int16_t kLaneQ[VLANES] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
                                                      2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
                                                      0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
  vi x = aie::load_v<VLANES>(kLaneQ);
  const vi four = aie::broadcast<int16_t, VLANES>(4);
  for (int p = 0; p < WORD_PAIRS; p++) {
    aie::store_v(tab, x);
    aie::store_v(tab + VLANES, x);
    tab += 2 * VLANES;
    x = aie::add(x, four);
  }
}

/// The next block: in and out of the slots in pp (PP_IDX_IN, PP_IDX_OUT).
/// Then flip each slot. tx0, tx1: the values of the stream of the levels (two buffers), ti: its experts.
/// tab: from moe_route_init.
extern "C" void moe_route_block(int32_t *in0, int32_t *in1, int32_t *out0, int32_t *out1, int32_t *pp, int16_t *tx0,
                                int16_t *tx1, int16_t *ti, int16_t *tab) {
  const int32_t *in = pp[PP_IDX_IN] ? in1 : in0;
  int32_t *out = pp[PP_IDX_OUT] ? out1 : out0;
  pp[PP_IDX_IN] ^= 1;
  pp[PP_IDX_OUT] ^= 1;
  trace_sync0();
  route_block((const bf16 *)in, out, (bf16 *)tx0, (bf16 *)tx1, ti, tab);
  trace_sync1();
}
