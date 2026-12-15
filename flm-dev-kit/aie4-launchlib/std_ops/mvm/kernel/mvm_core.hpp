//===- mvm_core.hpp - One core of mvm, one call a launch ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RTP: one packed word (RTP_IDX_PARAMS): the chunks of a panel (K / CHUNK_K), the panels of this core
// (RTP_PANELS_OFFSET), act (RTP_ACT_OFFSET), norm (RTP_NORM_OFFSET), xh (RTP_XH_OFFSET). x comes one time a launch (the x slot,
// a broadcast to the column) and starts the launch: the core body takes the x lock, then calls the kernel. Each chunk comes into w0 / w1 (q4k_kernel.hpp). One y goes out for
// each panel: PANEL_ROWS rows bf16(act(y)), or with GLU, the PANEL_ROWS / 2 values
// h = bf16(bf16(act(gate)) up) of a [gate | up] panel (act: ACT_NONE, ACT_GELU, ACT_SILU). Norm mode: the slot
// is [h | r | w], and the kernel makes x = rmsnorm(h + r) w.
// W format (W_BF16 / W_Q8 of the params header; the .cc defines MVM_W_BF16 / MVM_W_Q8 to match): Q4_K chunks
// (q4k_kernel.hpp), bf16 chunks of mm's packed layout, STEPS steps of [PANEL_ROWS n][TILE_K k], one MMAC a step
// (bf16w_chunk), or Q8_0 chunks, d fp16 [BLOCKS][PANEL_ROWS] then q int8 [BLOCKS][PANEL_ROWS][TILE_K], one MMAC a
// block (q8_blocks, hand asm), or MX33 tiles [kp 2][PANEL_ROWS n][UNIT_BYTES] against x made MX33 on the core
// (MVM_W_MX: mx_chunk, the MX MMAC).
//
// Before you include this file, include the params header of the program and
// set the alias: namespace params = <program>;  (mvm/iron/mvm_design.py has
// the numbers.)
//
//===----------------------------------------------------------------------===//

#pragma once

#if defined(MVM_W_BF16) || defined(MVM_W_Q8) || defined(MVM_W_MX)
#include <aie_api/aie.hpp>
#include <stdint.h>
#else
#include "q4k_kernel.hpp"
#endif

namespace mvm_kernel {
using namespace params;
#ifdef MVM_W_BF16
static_assert(W_BF16 == 1, "MVM_W_BF16 and the params header disagree");
#elif defined(MVM_W_Q8)
static_assert(W_Q8 == 1 && W_BF16 == 0, "MVM_W_Q8 and the params header disagree");
#elif defined(MVM_W_MX)
static_assert(W_MX == 1 && W_BF16 == 0, "MVM_W_MX and the params header disagree");
#else
static_assert(W_BF16 == 0, "MVM_W_BF16 and the params header disagree");
#endif
using acc_t = aie::accum<accfloat, PANEL_ROWS>;
using acc32_t = aie::accum<accfloat, 32>;
using f32x32 = aie::vector<float, 32>;
using bf16x32 = aie::vector<bfloat16, 32>;
inline constexpr int STEP = 64; // bf16 of a loop step (two vectors)
inline constexpr int ACT_LANES = PANEL_ROWS / 2; // lanes of an activation vector: the gate lanes, then the up lanes
inline constexpr float GELU_C = 0.7978845608028654f; // sqrt(2 / pi)
inline constexpr float GELU_K = 0.044715f;

/// bf16(act(g)) for N lanes. h = g / 2; silu: act = h (1 + tanh(h)); GELU, tanh form: act = h (1 + tanh(u)),
/// u = sqrt(2 / pi) (g + 0.044715 g^3). The tanh is the one of the core (aie::tanh<bfloat16>, not bit-exact to a
/// libm tanh). ACT_NONE: g. The caller sets the rounding mode conv_even.
template <int N>
static inline __attribute__((always_inline)) aie::vector<bfloat16, N> activate(aie::vector<bfloat16, N> g, int act) {
  if (act == ACT_NONE)
    return g;
  using vf = aie::vector<float, N>;
  aie::accum<accfloat, N> ga;
  ga.from_vector(g);
  const vf gf = ga.template to_vector<float>();
  const vf h = aie::mul(gf, 0.5f).template to_vector<float>();
  vf u = h;
  if (act == ACT_GELU) {
    const vf g2 = aie::mul(gf, gf).template to_vector<float>();
    aie::accum<accfloat, N> c(aie::broadcast<float, N>(GELU_C));
    const vf p = aie::mac(c, g2, aie::broadcast<float, N>(GELU_C * GELU_K)).template to_vector<float>();
    u = aie::mul(gf, p).template to_vector<float>();
  }
  aie::accum<accfloat, N> t;
  t.from_vector(aie::tanh<bfloat16>(u));
  const vf s = (act == ACT_SIGMOID) ? aie::broadcast<float, N>(0.5f) : h;
  return aie::mac(aie::accum<accfloat, N>(s), s, t.template to_vector<float>()).template to_vector<bfloat16>();
}

/// slot = [h | r | w] -> [bf16(h' w s) | h'], h' = bf16(h + r), s = 1 / rms(h'):
/// the arithmetic of rms_add, bit for bit.
static inline __attribute__((always_inline)) void add_norm(bfloat16 *restrict o, const bfloat16 *restrict x,
                                                           const bfloat16 *restrict r, const bfloat16 *restrict w) {
  bfloat16 *restrict h = o + D;
  acc32_t s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
#pragma clang loop min_iteration_count(D / STEP)
  for (int i = 0; i < D; i += STEP) {
    acc32_t a0, a1;
    a0.from_vector(aie::load_v<32>(x + i));
    a1.from_vector(aie::load_v<32>(x + i + 32));
    a0 = aie::add(a0, aie::load_v<32>(r + i));
    a1 = aie::add(a1, aie::load_v<32>(r + i + 32));
    bf16x32 h0 = a0.to_vector<bfloat16>(), h1 = a1.to_vector<bfloat16>();
    aie::store_v(h + i, h0);
    aie::store_v(h + i + 32, h1);
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
  }
  const float s =
      aie::invsqrt(aie::reduce_add(aie::add(s0.to_vector<float>(), s1.to_vector<float>())) * (1.0f / D) + EPS);
  const bfloat16 *restrict hr = o + D;
#pragma clang loop min_iteration_count(D / STEP)
  for (int i = 0; i < D; i += STEP) {
    f32x32 p0 = aie::mul(aie::load_v<32>(hr + i), aie::load_v<32>(w + i)).to_vector<float>();
    f32x32 p1 = aie::mul(aie::load_v<32>(hr + i + 32), aie::load_v<32>(w + i + 32)).to_vector<float>();
    aie::store_v(o + i, aie::mul(p0, s).to_vector<bfloat16>());
    aie::store_v(o + i + 32, aie::mul(p1, s).to_vector<bfloat16>());
  }
}

#ifdef MVM_W_BF16
/// y += the PANEL_ROWS rows of one bf16 chunk (STEPS steps of [PANEL_ROWS n][TILE_K k]) against x[CHUNK_K].
/// The staging of step s + 1 is loaded while the MMAC of step s runs (dqmm's mm_chunk). zero: y starts at 0.
static inline __attribute__((always_inline)) void bf16w_chunk(v64accfloat &y, const bfloat16 *restrict w,
                                                              const bfloat16 *restrict x, int zero) {
  load_staging((v64bfloat16 *)w);
#pragma unroll
  for (int s = 0; s < STEPS - 1; s++) {
    staging_to_matrix_m32x64bfloat16();
    load_staging((v64bfloat16 *)(w + (s + 1) * STEP_LEN));
    y = mac_conf(*(const v32bfloat16 *)(x + s * TILE_K), y, zero);
    zero = 0;
  }
  staging_to_matrix_m32x64bfloat16();
  y = mac_conf(*(const v32bfloat16 *)(x + (STEPS - 1) * TILE_K), y, zero);
}
#endif

#ifdef MVM_W_Q8
// Q8_0, w = fp32(d) q, no rounding of w. The MMAC takes u = q ^ 0x80 = q + 128 as the staged bf16 bits 0x00uu =
// u 2^-133, exact (the staging trick of q4k_kernel.hpp). x is scaled to xs = x 2^k (exact) so that the products stay
// normal fp32. A block: P' = xs_b . u 2^-133 (one MMAC), then y += d_b P' + d_b cneg_b with cneg_b = -2^-126 sum xs_b,
// so y = sum_b d_b 2^(k - 133) (x_b . q); y 2^(133 - k) at the end of the panel. Only fp32 sums round. The blocks of a
// chunk are a hand asm leaf (kernel/asm/gen_q8_blocks_asm.py): Peano scheduled the C form at ~310 cycles a block
// (II 38 in asm) and once read a stale block scale.
using f32x64 = aie::vector<float, PANEL_ROWS>;
static inline __attribute__((always_inline)) float pow2f(int e) {
  union { int i; float f; } u;
  u.i = (e + 127) << 23;
  return u.f;
}

/// xs = x 2^k (K values), cneg[b] = -2^-126 sum of xs over block b; k = X_EXP_TOP - exponent(max |x|), clamped.
/// Gives f = 2^(133 - k).
static inline float q8_prep(bfloat16 *restrict xs, float *restrict cneg, const bfloat16 *restrict x, int K) {
  const int16_t *restrict xi = (const int16_t *)x;
  const aie::vector<int16_t, 64> mask = aie::broadcast<int16_t, 64>(0x7fff);
  aie::vector<int16_t, 64> m = aie::zeros<int16_t, 64>();
  for (int i = 0; i < K; i += 64)
    m = aie::max(m, aie::bit_and(aie::load_v<64>(xi + i), mask));
  int k = X_EXP_TOP - (aie::reduce_max(m) >> 7);
  k = k < X_SHIFT_MIN ? X_SHIFT_MIN : (k > X_SHIFT_MAX ? X_SHIFT_MAX : k);
  union { uint16_t u; bfloat16 b; } tk;
  tk.u = (uint16_t)((k + 127) << 7);
  for (int i = 0; i < K; i += 32)
    aie::store_v(xs + i, aie::mul(aie::load_v<32>(x + i), tk.b).to_vector<bfloat16>());
  for (int b = 0; b < K / TILE_K; ++b)
    cneg[b] = aie::reduce_add(acc32_t(aie::load_v<32>(xs + b * TILE_K)).to_vector<float>()) * -pow2f(-126);
  return pow2f(133 - k);
}

// The BLOCKS blocks of one chunk: y[PANEL_ROWS] fp32 += sum_b d_b (P'_b + cneg_b) (kernel/asm/q8_blocks.s).
extern "C" void q8_blocks(const uint8_t *q, const bfloat16 *xs, const uint8_t *d, const float *cneg, float *y);
static_assert(BLOCKS == 8 && TILE_K == 32 && PANEL_ROWS == 64 && Q_OFF == 1024, "see gen_q8_blocks_asm.py");
#endif

#ifdef MVM_W_MX
// MX33 W against MX33 x on the MX MMAC (fp32 sums). x_mx is kept in the store layout of the core's MX conversion
// (XMX_UNIT_BYTES per 64 values; the MMAC reads it back as the A operand). A staging of the W matrix is 32 units
// (32 rows x 128 k): the MMAC sees unit j as matrix columns 2 j (k 0..63) and 2 j + 1 (k 64..127). So
// A = x k 0..63 gives row j in lane 2 j of acc E, A = x k 64..127 in lane 2 j + 1 of acc O, and the row sum is
// E[2 j] + O[2 j + 1] (fp32), once a panel. The same E / O scheme as attn_fused's MX QK.
static_assert(PANEL_ROWS == 64 && CHUNK_K == 256 && UNIT_BYTES == 132 && XMX_UNIT_BYTES == 72, "the MX tile sizes");
using v16f = aie::vector<float, 16>;

/// x_mx = MX33 of the bf16 x[K] (the hardware conversion), in the store layout. Both quantize helpers are noinline:
/// inlined into launch(), Peano ran out of registers on mvm_mxw_glu at D 2048.
__attribute__((noinline)) static void mx_quant_bf16(int8_t *restrict out, const bfloat16 *restrict x, int K) {
  v64mxint8_ebs32_unaligned *p = (v64mxint8_ebs32_unaligned *)out;
  fifo_state_t fs;
  fifo_st_reset(fs);
  for (int i = 0; i < K; i += 64) {
    aie::accum<accfloat, 64> a;
    a.from_vector(aie::load_v<64>(x + i));
    fifo_st_push_conv_v64mxint8_ebs32(p, a.to_native(), fs);
  }
  fifo_st_flush(p, fs);
}

/// Norm mode: x_mx = MX33 of r = h' w s in fp32, s = 1 / sqrt(mean(h'^2) + EPS): rms_add mxint8's arithmetic bit for
/// bit (its sums, its shuffle reduction and its Newton invsqrt; add_norm's s is aie::invsqrt, the one of rms_add bf16).
__attribute__((noinline)) static void mx_quant_norm(int8_t *restrict out, const bfloat16 *restrict h,
                                                    const bfloat16 *restrict w) {
  acc32_t s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
  for (int i = 0; i < D; i += STEP) {
    const bf16x32 h0 = aie::load_v<32>(h + i), h1 = aie::load_v<32>(h + i + 32);
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
  }
  const f32x32 t32 = aie::add(s0.to_vector<float>(), s1.to_vector<float>());
  v16f t = aie::add(t32.extract<16>(0), t32.extract<16>(1));
  t = aie::add(t, aie::shuffle_down(t, 8));
  t = aie::add(t, aie::shuffle_down(t, 4));
  t = aie::add(t, aie::shuffle_down(t, 2));
  t = aie::add(t, aie::shuffle_down(t, 1));
  v16f m = aie::mul(aie::broadcast<float, 16>(t[0]), 1.0f / D).to_vector<float>();
  m = aie::add(m, aie::broadcast<float, 16>(EPS));
  const v16f half = aie::mul(m, 0.5f).to_vector<float>();
  v16f y = aie::sub(aie::broadcast<int32, 16>(0x5f3759df), aie::downshift(m.cast_to<int32>(), 1)).cast_to<float>();
  for (int it = 0; it < 3; it++) {
    const v16f a = aie::mul(y, y).to_vector<float>();
    const v16f b = aie::mul(half, a).to_vector<float>();
    const v16f c = aie::sub(aie::broadcast<float, 16>(1.5f), b);
    y = aie::mul(y, c).to_vector<float>();
  }
  const float s = y[0];
  v64mxint8_ebs32_unaligned *p = (v64mxint8_ebs32_unaligned *)out;
  fifo_state_t fs;
  fifo_st_reset(fs);
  for (int i = 0; i < D; i += STEP) {
    const f32x32 p0 = aie::mul(aie::load_v<32>(h + i), aie::load_v<32>(w + i)).to_vector<float>();
    const f32x32 p1 = aie::mul(aie::load_v<32>(h + i + 32), aie::load_v<32>(w + i + 32)).to_vector<float>();
    const aie::accum<accfloat, 64> a = aie::concat(aie::mul(p0, s), aie::mul(p1, s));
    fifo_st_push_conv_v64mxint8_ebs32(p, a.to_native(), fs);
  }
  fifo_st_flush(p, fs);
}

/// W units [32 rows][UNIT_BYTES] at `at` -> the MX matrix register. A staging pop does not fill the FIFO: one fill
/// before each pop (attn_fused NOTES: pop n needs ceil((n + 1) 132 / 128) fills).
static inline __attribute__((always_inline)) void mx_stage(const uint8_t *at) {
  fifo_state_t f;
  v128mxint8_ebs32_unaligned *restrict p = (v128mxint8_ebs32_unaligned *)at;
  fifo_ld_reset(p, f);
  fifo_ld_fill(p, f);
#pragma clang loop unroll(full)
  for (unsigned j = 0; j < 32; j++) {
    fifo_ld_pop_1d_byte_staging(p, f, 0, j);
    if (j < 31)
      fifo_ld_fill(p, f);
  }
  staging_to_matrix_m64x64mxint8();
}

/// acc[2 g] (E) and acc[2 g + 1] (O) of row group g += one tile (CHUNK_K k) against x_mx of the chunk.
/// zero: the first chunk of a panel (the accumulators start at 0).
static inline __attribute__((always_inline)) void mx_chunk(v64accfloat *acc, const uint8_t *w, const int8_t *xq,
                                                           int zero) {
#pragma unroll
  for (int kp = 0; kp < 2; kp++) {
    fifo_state_t f;
    addr_t cnt = 0;
    v128mxint8_ebs8_unaligned *restrict p = (v128mxint8_ebs8_unaligned *)(xq + 2 * kp * XMX_UNIT_BYTES);
    fifo_ld_reset(p, f);
    const v128mxint8_ebs8 a = fifo_ld_pop_2d_byte(p, f, 0, 0, cnt, 0);
    const int first = zero && kp == 0;
#pragma unroll
    for (int g = 0; g < 2; g++) {
      mx_stage(w + (2 * kp + g) * 32 * UNIT_BYTES);
      acc[2 * g] = mac_conf(extract_v64mxint8_ebs8(a, 0), acc[2 * g], first);
      acc[2 * g + 1] = mac_conf(extract_v64mxint8_ebs8(a, 1), acc[2 * g + 1], first);
    }
  }
}

/// The PANEL_ROWS row sums of a panel: row 32 g + j = E_g[2 j] + O_g[2 j + 1] (fp32).
static inline __attribute__((always_inline)) aie::vector<float, PANEL_ROWS> mx_rows(const v64accfloat *acc) {
  aie::vector<float, 32> r[2];
#pragma unroll
  for (int g = 0; g < 2; g++) {
    const aie::vector<float, 64> e = aie::accum<accfloat, 64>(acc[2 * g]).to_vector<float>();
    const aie::vector<float, 64> o = aie::accum<accfloat, 64>(acc[2 * g + 1]).to_vector<float>();
    r[g] = aie::add(aie::filter_even(e, 1), aie::filter_odd(o, 1));
  }
  return aie::concat(r[0], r[1]);
}
#endif

#if defined(MVM_W_BF16) || defined(MVM_W_Q8) || defined(MVM_W_MX)

// act in fp32 (bf16w): act(g) = g sigmoid(z), z = g (silu) or 2 sqrt(2 / pi) (g + 0.044715 g^3) (GELU, tanh form:
// 1 + tanh(t) = 2 sigmoid(2 t)). sigmoid: e = 2^(-|z| log2 e), r = 1 / (1 + e) by two Newton steps from a linear
// guess (mm's and dqmm's GLU code); sigmoid = r (z >= 0) or e r. The NLF tanh of design bf16 is 1e-2 off.
inline constexpr float NEG_LOG2E = -1.4426950408889634f;
inline constexpr float RCP_C0 = 24.0f / 17.0f, RCP_C1 = 8.0f / 17.0f;
static inline __attribute__((always_inline)) f32x32 act_f32(f32x32 g, int act) {
  if (act == ACT_NONE)
    return g;
  f32x32 z = g;
  if (act == ACT_GELU) {
    const f32x32 g2 = aie::mul(g, g).to_vector<float>();
    acc32_t c(aie::broadcast<float, 32>(2 * GELU_C));
    z = aie::mul(g, aie::mac(c, g2, 2 * GELU_C * GELU_K).to_vector<float>()).to_vector<float>();
  }
  const f32x32 e = aie::exp2<float>(
      aie::min(aie::mul(z, NEG_LOG2E).to_vector<float>(), aie::mul(z, -NEG_LOG2E).to_vector<float>()));
  const f32x32 d = aie::add(e, 1.0f); // [1, 2]
  f32x32 r = aie::msc(acc32_t(aie::broadcast<float, 32>(RCP_C0)), d, RCP_C1).to_vector<float>();
#pragma unroll
  for (int it = 0; it < 2; it++)
    r = aie::mul(r, aie::msc(acc32_t(aie::broadcast<float, 32>(2.0f)), d, r).to_vector<float>()).to_vector<float>();
  const f32x32 sig = aie::select(r, aie::mul(e, r).to_vector<float>(), aie::lt(z, 0.0f));
  return aie::mul(g, sig).to_vector<float>();
}
#endif

} // namespace mvm_kernel

/// pp[0 .. n) = 0. The core calls it one time, before its loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

#if !defined(MVM_W_BF16) && !defined(MVM_W_Q8) && !defined(MVM_W_MX)
/// The picker matrix of q4k::chunk. The core calls it one time.
extern "C" void make_pick(bfloat16 *pick) { q4k::make_pick(pick); }
#endif

namespace mvm_kernel {

/// One launch of a core: x is in the slot (the core body took the x lock before the call), and the host wrote
/// the RTP word before it sent x. Do not take the x lock here: Peano can move a load of the RTP word in front
/// of a lock intrinsic (it orders only the accesses of its pointer), and the core then reads the old word.
/// The int32 arguments are lock values, then the packet id of y. y_out is the y slot: the kernel writes the
/// packet header in word Y_HDR_IDX and the data at Y_DATA_OFFSET; the MM2S BD sends both. The xh bit of the
/// RTP word: at the end, send [x | h'] (XH_LEN bf16) through the y slot in pieces of Y_LEN, packet PKT_XH.
inline void launch(uint8_t *restrict w0, uint8_t *restrict w1, bfloat16 *xl, bfloat16 *restrict y_out,
                   const int32_t *restrict rtp, [[maybe_unused]] const bfloat16 *restrict pick, int32_t *restrict pp,
                   int32_t w_prod, int32_t w_cons, int32_t x_prod, int32_t y_prod, int32_t y_cons, int32_t y_pkt) {
  using namespace params;
  bfloat16 *restrict yd = y_out + Y_DATA_OFFSET;
  int32_t *restrict y_hdr = reinterpret_cast<int32_t *>(y_out) + Y_HDR_IDX;
  const int32_t word = rtp[RTP_IDX_PARAMS];
  const int chunks = word & ((1 << RTP_PANELS_OFFSET) - 1);
  const int panels = (word >> RTP_PANELS_OFFSET) & ((1 << (RTP_ACT_OFFSET - RTP_PANELS_OFFSET)) - 1);
  const int act = (word >> RTP_ACT_OFFSET) & 3;
  const int sends_xh = (word >> RTP_XH_OFFSET) & 1;
  if (((word >> RTP_NORM_OFFSET) & 1) && (panels > 0 || sends_xh)) {
    const aie::rounding_mode rm = aie::get_rounding();
    aie::set_rounding(aie::rounding_mode::conv_even);
    mvm_kernel::add_norm(xl, xl, xl + D, xl + 2 * D);
    aie::set_rounding(rm);
  }
  if (panels > 0) {
#ifdef MVM_W_Q8
    // x 2^k and the block sums, one time a launch (on the stack, bank 0); ya: y of a panel in fp32
    alignas(aie::vector_decl_align) bfloat16 xs[X_K];
    alignas(aie::vector_decl_align) float cneg[X_K / TILE_K];
    alignas(aie::vector_decl_align) float ya[PANEL_ROWS];
    const float f = mvm_kernel::q8_prep(xs, cneg, xl, chunks * CHUNK_K);
#elif defined(MVM_W_MX)
    // x_mx, one time a launch (on the stack, bank 0). Norm mode: from h' and gamma (the slot is [x | h' | gamma]).
    alignas(aie::vector_decl_align) int8_t xmx[X_K / 64 * XMX_UNIT_BYTES + 128];
    {
      const aie::rounding_mode rm = aie::get_rounding();
      aie::set_rounding(aie::rounding_mode::conv_even);
      if ((word >> RTP_NORM_OFFSET) & 1)
        mvm_kernel::mx_quant_norm(xmx, xl + D, xl + 2 * D);
      else
        mvm_kernel::mx_quant_bf16(xmx, xl, chunks * CHUNK_K);
      aie::set_rounding(rm);
    }
#elif !defined(MVM_W_BF16)
    // The x part of a chunk is the same for each panel: make it one time (on the stack, bank 0).
    q4k::XChunk xc[X_K / CHUNK_K];
    for (int c = 0; c < chunks; ++c)
      xc[c] = q4k::x_chunk(xl + c * CHUNK_K);
#endif
    uint8_t *const w[2] = {w0, w1};
#pragma clang loop min_iteration_count(1)
    for (int p = 0; p < panels; ++p) {
#ifdef MVM_W_BF16
      v64accfloat ya = undef_v64accfloat();
#pragma clang loop min_iteration_count(1)
      for (int c = 0; c < chunks; ++c) {
        const int si = pp[PP_IDX_W];
        pp[PP_IDX_W] = si ^ 1;
        acquire_greater_equal(w[si], w_cons, 1);
        mvm_kernel::bf16w_chunk(ya, (const bfloat16 *)w[si], xl + c * CHUNK_K, c == 0);
        release(w[si], w_prod, 1);
      }
      const mvm_kernel::acc_t y(ya);
#elif defined(MVM_W_Q8)
      aie::store_v(ya, aie::zeros<float, 32>());
      aie::store_v(ya + 32, aie::zeros<float, 32>());
#pragma clang loop min_iteration_count(1)
      for (int c = 0; c < chunks; ++c) {
        const int si = pp[PP_IDX_W];
        pp[PP_IDX_W] = si ^ 1;
        acquire_greater_equal(w[si], w_cons, 1);
        q8_blocks(w[si] + Q_OFF, xs + c * CHUNK_K, w[si], cneg + c * BLOCKS, ya);
        release(w[si], w_prod, 1);
      }
      const mvm_kernel::acc_t y(aie::mul(aie::load_v<PANEL_ROWS>(ya), f));
#elif defined(MVM_W_MX)
      v64accfloat acc[4] = {undef_v64accfloat(), undef_v64accfloat(), undef_v64accfloat(), undef_v64accfloat()};
#pragma clang loop min_iteration_count(1)
      for (int c = 0; c < chunks; ++c) {
        const int si = pp[PP_IDX_W];
        pp[PP_IDX_W] = si ^ 1;
        acquire_greater_equal(w[si], w_cons, 1);
        mvm_kernel::mx_chunk(acc, w[si], xmx + c * 4 * XMX_UNIT_BYTES, c == 0);
        release(w[si], w_prod, 1);
      }
      mvm_kernel::acc_t y;
      y.from_vector(mvm_kernel::mx_rows(acc));
#else
      q4k::acc_t y = aie::zeros<accfloat, PANEL_ROWS>();
#pragma clang loop min_iteration_count(1)
      for (int c = 0; c < chunks; ++c) {
        const int si = pp[PP_IDX_W];
        pp[PP_IDX_W] = si ^ 1;
        acquire_greater_equal(w[si], w_cons, 1);
        q4k::chunk(y, w[si], xl + c * CHUNK_K, xc[c], pick);
        release(w[si], w_prod, 1);
      }
#endif
      acquire_greater_equal(y_out, y_prod, 1);
      *y_hdr = y_pkt;
#if defined(MVM_W_BF16) || defined(MVM_W_Q8) || defined(MVM_W_MX)
      {
        // g, u fp32: GLU h = bf16(bf16(act(g)) u); else y = bf16(act(y))
        using namespace mvm_kernel;
        const aie::rounding_mode rm = aie::get_rounding();
        aie::set_rounding(aie::rounding_mode::conv_even);
        const aie::vector<float, PANEL_ROWS> yf = y.to_vector<float>();
        const f32x32 a0 = act_f32(yf.extract<32>(0), act);
        if constexpr (GLU) {
          acc32_t s;
          s.from_vector(acc32_t(a0).to_vector<bfloat16>());
          aie::store_v(yd, aie::mul(s.to_vector<float>(), yf.extract<32>(1)).to_vector<bfloat16>());
        } else {
          aie::store_v(yd, acc32_t(a0).to_vector<bfloat16>());
          aie::store_v(yd + 32, acc32_t(act_f32(yf.extract<32>(1), act)).to_vector<bfloat16>());
        }
        aie::set_rounding(rm);
      }
#else
      if constexpr (GLU) {
        // h = bf16(bf16(act(g)) u)
        using namespace mvm_kernel;
        const aie::rounding_mode rm = aie::get_rounding();
        aie::set_rounding(aie::rounding_mode::conv_even);
        aie::vector<bfloat16, PANEL_ROWS> gu = y.to_vector<bfloat16>();
        aie::vector<bfloat16, ACT_LANES> sg = activate<ACT_LANES>(gu.extract<ACT_LANES>(0), act);
        aie::store_v(yd, aie::mul(sg, gu.extract<ACT_LANES>(1)).to_vector<bfloat16>());
        aie::set_rounding(rm);
      } else if (act == ACT_NONE) {
        aie::store_v(yd, y.to_vector<bfloat16>());
      } else {
        using namespace mvm_kernel;
        const aie::rounding_mode rm = aie::get_rounding();
        aie::set_rounding(aie::rounding_mode::conv_even);
        aie::vector<bfloat16, PANEL_ROWS> yb = y.to_vector<bfloat16>();
        aie::store_v(yd, activate<ACT_LANES>(yb.extract<ACT_LANES>(0), act));
        aie::store_v(yd + ACT_LANES, activate<ACT_LANES>(yb.extract<ACT_LANES>(1), act));
        aie::set_rounding(rm);
      }
#endif
      release(y_out, y_cons, 1);
    }
  }
  if (sends_xh) { // one packet PKT_XH a piece; the shim BD takes all pieces (FoT off)
    for (int i = 0; i < XH_LEN; i += Y_LEN) {
      acquire_greater_equal(y_out, y_prod, 1);
      *y_hdr = PKT_XH;
      aie::store_v(yd, aie::load_v<Y_LEN>(xl + i));
      release(y_out, y_cons, 1);
    }
  }
  release(xl, x_prod, 1);
}

} // namespace mvm_kernel

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One launch of a core (arguments: mvm_kernel::launch; bf16w, q8w and mxw have no picker).
#if defined(MVM_W_BF16) || defined(MVM_W_Q8) || defined(MVM_W_MX)
extern "C" void mvm_core(uint8_t *restrict w0, uint8_t *restrict w1, bfloat16 *xl, bfloat16 *restrict y_out,
                         const int32_t *restrict rtp, int32_t *restrict pp, int32_t w_prod, int32_t w_cons,
                         int32_t x_prod, int32_t y_prod, int32_t y_cons, int32_t y_pkt) {
  const bfloat16 *pick = nullptr;
#else
extern "C" void mvm_core(uint8_t *restrict w0, uint8_t *restrict w1, bfloat16 *xl, bfloat16 *restrict y_out,
                         const int32_t *restrict rtp, const bfloat16 *restrict pick, int32_t *restrict pp,
                         int32_t w_prod, int32_t w_cons, int32_t x_prod, int32_t y_prod, int32_t y_cons,
                         int32_t y_pkt) {
#endif
  trace_sync0(); // trace sync points (make trace): the start and the end of the launch
  mvm_kernel::launch(w0, w1, xl, y_out, rtp, pick, pp, w_prod, w_cons, x_prod, y_prod, y_cons, y_pkt);
  trace_sync1();
}
