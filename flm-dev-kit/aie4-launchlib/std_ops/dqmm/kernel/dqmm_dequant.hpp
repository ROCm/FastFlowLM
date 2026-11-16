//===- dqmm_dequant.hpp - Q4_K chunk -> bf16 W in the MMAC order -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The dequant of one Q4_K chunk (N_TILE rows x K_CHUNK k) into
// W[Q4_GROUPS][N_TILE][K_INNER] (k fastest: one MMAC matrix image a group).
// All programs of dqmm use it (the op `dequant` has its own copy).
//
// Before you include this file, include the params header of the program and
// set the alias: namespace params = <program>;
//
// The word loop runs as two passes over the chunk (low nibble rows, high nibble rows) at 4 cycles a half word
// (8 a word). The one-pass loop (10 cycles a word, the same W bits) went out on 2026-11-12: the two-pass loop made
// every program 2.5 to 10 % faster (dqmm/NOTES.md, "Final pass").
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>

typedef bfloat16 bf16;

namespace dqmm_kernel {
using namespace params;

// bf16 has an 8 bit mantissa: on [128, 256) its ulp is 1, and the bit pattern
// 0x4300 | q is 128 + q for each nibble q. The dequant unpacks the nibbles to
// bytes and puts 0x43 in the high byte: a uint4 -> bf16 conversion with no
// arithmetic. The offset of each row removes the 128.
inline constexpr uint8 Q4_BIASED_EXP_BYTE = 0x43;
inline constexpr float NIBBLE_BIAS = 128.0f;

// A picked value is v 2^-13 (a staged byte v is the bf16 v 2^-133; the
// picker is 2^120).
inline constexpr float PICK_SCALE = 0x1p120f;
inline constexpr float PICK_UNSCALE = 0x1p13f;

// The s | m bytes of a chunk come first: STAGE_ROWS staging rows of
// STAGE_BYTES. For half h of the rows (rows HALF h .. HALF h + HALF - 1),
// pick row PICK_HALF h + g gives s_g and pick row PICK_HALF h + Q4_GROUPS + g
// gives m_g.
inline constexpr int STAGE_BYTES = 64;
inline constexpr int STAGE_ROWS = CHUNK_S_OFF / STAGE_BYTES;
inline constexpr int HALF = N_TILE / 2; // rows of a half chunk
inline constexpr int PICK_HALF = 2 * Q4_GROUPS; // s and m of each group
static_assert(HALF == PICK_LANES, "a picked vector is the rows of a half chunk");
static_assert(2 * PICK_HALF == PICK_LANES, "the picker has the s and m of the two halves");

// The nibbles: a word is QWORD_ROWS rows of K_INNER k.
inline constexpr int QWORD_ROWS = 4;
inline constexpr int QWORD_BYTES = QWORD_ROWS * K_INNER / 2;
inline constexpr int QWORDS = N_TILE / QWORD_ROWS; // words of a group

/// pick[t][i] = 2^120 (i == t), else 0: PICK_LANES x PICK_LANES. The core
/// calls it one time, before its loop.
// Called one time: not optimized (a short loop; the optimized one is 896 B of the 16128 B of program memory).
__attribute__((optnone, noinline)) inline void fill_pick(bf16 *restrict pick) {
  for (int t = 0; t < PICK_LANES; t++)
    for (int i = 0; i < PICK_LANES; i++)
      pick[PICK_LANES * t + i] = i == t ? bf16(PICK_SCALE) : bf16(0.0f);
}

/// An MMAC of the staged s | m bytes against pick row t: value t (of the
/// staged matrix) in lanes 0 .. PICK_LANES - 1, times 2^-13 (exact).
inline __attribute__((always_inline)) aie::vector<float, PICK_LANES> picked(const bf16 *a) {
  aie::accum<accfloat, 64> p(mac_conf(*(const v32bfloat16 *)a, undef_v64accfloat(), true));
  return p.to_vector<float>().extract<PICK_LANES>(0);
}

/// HALF bf16 times 2^13, as fp32 (exact).
inline __attribute__((always_inline)) aie::vector<float, HALF> times_2_13(const bf16 *p) {
  aie::accum<accfloat, HALF> a;
  a.from_vector(aie::load_v<HALF>(p));
  return aie::mul(a.to_vector<float>(), PICK_UNSCALE).to_vector<float>();
}

/// For each (group, row) of the chunk: a = bf16(S s_g), c = bf16(M m_g), and
/// the offset of the biased nibble, c - 128 a, in fp32 (exact: a and c are
/// bf16 and 128 is a power of two). The order is [half][group][row of the half]: the order of half_rows.
inline __attribute__((always_inline)) void chunk_scales(const uint8 *restrict qw, bf16 *restrict a_s,
                                                        float *restrict c_s, const bf16 *restrict pick) {
#pragma unroll
  for (int r = 0; r < STAGE_ROWS; r++)
    insert_staging(v64bfloat16(to_v64uint16(*(const v64uint8 *)(qw + STAGE_BYTES * r))), r);
  staging_to_matrix_m32x64bfloat16();

  const bf16 *pS = (const bf16 *)(qw + CHUNK_S_OFF);
  const bf16 *pM = (const bf16 *)(qw + CHUNK_M_OFF);
  const aie::vector<float, HALF> S13[2] = {times_2_13(pS), times_2_13(pS + HALF)};
  const aie::vector<float, HALF> M13[2] = {times_2_13(pM), times_2_13(pM + HALF)};
#pragma unroll
  for (int g = 0; g < Q4_GROUPS; g++) {
    aie::vector<bf16, HALF> a[2];
    aie::vector<float, HALF> off[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      // s S and m M are exact in fp32 (8 x 8 bits); one rounding to bf16
      a[h] = aie::mul(picked(pick + PICK_LANES * (PICK_HALF * h + g)), S13[h]).to_vector<bf16>();
      aie::vector<bf16, HALF> c =
          aie::mul(picked(pick + PICK_LANES * (PICK_HALF * h + Q4_GROUPS + g)), M13[h]).to_vector<bf16>();
      aie::accum<accfloat, HALF> o;
      o.from_vector(c);
      off[h] = aie::msc(o, a[h], bf16(NIBBLE_BIAS)).to_vector<float>();
      aie::store_v(a_s + (h * Q4_GROUPS + g) * HALF, a[h]);
      aie::store_v(c_s + (h * Q4_GROUPS + g) * HALF, off[h]);
    }
  }
}

/// The rows of nibble half H (0: the low nibbles, rows 2v, 2v + 1 of each group; 1: the high nibbles, rows
/// 2v + HALF, 2v + HALF + 1) of all words of the chunk -> w. A template: H picks the shuffle at compile time.
/// Per word 4 V slot ops and 4 scalar loads: 4 cycles.
template <int H>
inline __attribute__((always_inline)) void half_rows(bf16 *restrict w, const uint8 *restrict qs, const bf16 *restrict pa,
                                                     const float *restrict pc, aie::vector<uint8, QWORD_BYTES> bias,
                                                     aie::vector<float, K_INNER> ones) {
#pragma clang loop min_iteration_count(Q4_GROUPS * QWORDS)
  for (int i = 0; i < Q4_GROUPS * QWORDS; i++) {
    aie::vector<uint4, 2 * QWORD_BYTES> q = aie::load_v<2 * QWORD_BYTES>((const uint4 *)qs);
    qs += QWORD_BYTES;
    aie::vector<uint8, 2 * QWORD_BYTES> qb = aie::unpack(q);
    auto lh = aie::interleave_unzip(qb.extract<QWORD_BYTES>(0), qb.extract<QWORD_BYTES>(1), 1);
    auto z = aie::interleave_zip(H ? lh.second : lh.first, bias, 1);
    const aie::vector<bf16, K_INNER> x[2] = {aie::vector_cast<bf16>(z.first), aie::vector_cast<bf16>(z.second)};
#pragma unroll
    for (int j = 0; j < 2; j++) {
      // w = (128 + q) a + (c - 128 a). The offset comes in as 1.0 x offset: exact, and a V slot op (a broadcast
      // is an M slot op, as the shuffles are).
      aie::accum<accfloat, K_INNER> acc = aie::mul(ones, pc[j]);
      acc = aie::mac(acc, x[j], pa[j]);
      aie::store_v(w + j * K_INNER, acc.to_vector<bf16>());
    }
    pa += 2;
    pc += 2;
    // the next word; after the last of a group, the next group: skip the rows of the other half
    w += 2 * K_INNER + (((i + 1) & (QWORDS - 1)) == 0 ? HALF * K_INNER : 0);
  }
}

/// The chunk in qw -> W[g][n][k]. scale_l1: SCALE_WORDS int32.
__attribute__((noinline)) void dequant_chunk(bf16 *restrict W, const uint8 *restrict qw, uint8 *restrict scale_l1,
                                             const bf16 *restrict pick) {
  bf16 *a_s = (bf16 *)scale_l1;
  float *c_s = (float *)(scale_l1 + Q4_GROUPS * N_TILE * sizeof(bf16));
  chunk_scales(qw, a_s, c_s, pick);

  const aie::vector<uint8, QWORD_BYTES> bias = aie::broadcast<uint8, QWORD_BYTES>(Q4_BIASED_EXP_BYTE);
  const aie::vector<float, K_INNER> ones = aie::broadcast<float, K_INNER>(1.0f);
  half_rows<0>(W, qw + CHUNK_QS_OFF, a_s, c_s, bias, ones);
  half_rows<1>(W + HALF * K_INNER, qw + CHUNK_QS_OFF, a_s + Q4_GROUPS * HALF, c_s + Q4_GROUPS * HALF, bias, ones);
}

} // namespace dqmm_kernel

/// pick = the picker matrix of the dequant. The core calls it one time,
/// before its loop.
extern "C" void make_pick(bf16 *pick) { dqmm_kernel::fill_pick(pick); }
