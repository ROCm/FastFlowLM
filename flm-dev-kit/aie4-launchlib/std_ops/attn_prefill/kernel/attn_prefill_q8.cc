//===- attn_prefill_q8.cc - Q8_1 GQA prefill (stream-fed K/V) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Phase 1 (per KV head, blocks/2 waves of 2 blocks):
//   - Receive Q8_1 K block (4,608 words) in y_all[0..4608), dequantize half (r & 1)
//     (2 slices of 16 rows = 2,048 words each) into P and send via CT_MM2S_OUT (2,304 words).
//   - Receive Q8_1 V block in 2 chunks of 2,304 words into P + GM_OFFSET, dequantize
//     d = 128*(r & 1)..+127 into y_all[0..4096) (zeroing keys >= valid), transpose 2 64x64
//     V^T tiles into P[0..2048) via 32x32 bf16 identity, and send via CT_MM2S_OUT.
// Phase 2 (per KV head):
//   - Receive Q8_1 q block (4,608 words) in y_all[0..4608), dequantize directly into step-order
//     bf16 Q (0x18000), run asm_row/attn_asm.s verbatim, then for chunk = 0..1: receive Q8_1
//     gate chunk into P + GM_OFFSET, dequantize in-place in P, run asm_row/fin_asm.s, quantize
//     P[0..4096) in-place to Q8_1 in P[0..2304), and send via CT_MM2S_OUT.
//
//===----------------------------------------------------------------------===//

#include "attn_prefill_q8_params.hpp"

#include <aie_api/aie.hpp>
#include <stdint.h>

using namespace attn_prefill_q8;
using bf16 = bfloat16;

extern "C" {
void attn_mm(const bf16 *x, const void *port, const float *yl, float *ys, int steps, int cfg0, int store);
void attn_pv(const bf16 *x, const void *port, const float *yl, float *ys, int steps, int cfg0, int store);
void attn_exp(bf16 *P, const bf16 *xb, const bf16 *img, bf16 *P1, float c);
void attn_l(const bf16 *P, float *ones_l);
void attn_hdr(int32_t *dst, const void *port, int pairs);
void attn_fin_asm(bf16 *g, const float *y, const float *l, int n);
}
__asm__(".include \"asm_row/attn_asm.s\"");
__asm__(".include \"asm_row/fin_asm.s\"");

namespace {
const void *const PORT_K = (const void *)0;
const void *const PORT_V = (const void *)1;
constexpr int HALF_ELEMS = ROWS_Q * 32;
constexpr uint16_t BF16_ONE = 0x3f80, BF16_MASK = 0xc580, BF16_RESCALE = 0xc380;
static_assert(RESCALE_RAW == 256.0f && HEAD_DIM == 256);
#define COLD __attribute__((noinline, minsize))

inline __attribute__((always_inline)) uint32_t keep_bits(int n) { return n <= 0 ? 0u : n >= 32 ? ~0u : (1u << n) - 1u; }

struct Tables {
  uint16_t tab[(TOKENS + 1) * 32], xrow[TOKENS * 32];
};
constexpr Tables make_tables() {
  Tables t{};
  for (int k = 0; k <= TOKENS; k++)
    for (int i = 0; i < 32; i++)
      t.tab[k * 32 + i] =
          i == 0 ? BF16_ONE : i >= RS_LANE ? BF16_RESCALE : i >= MASK_LANE && i < MASK_LANE + k ? BF16_MASK : 0;
  for (int k = 0; k < TOKENS; k++) t.xrow[k * 32 + MASK_LANE + k] = BF16_ONE;
  return t;
}
alignas(aie::vector_decl_align) const Tables TABLES = make_tables();

COLD void row_bias(const float *__restrict S, uint16_t *__restrict xb, uint16_t *__restrict cnt, int t0) {
  alignas(aie::vector_decl_align) float m[ROWS_Q];
  alignas(aie::vector_decl_align) bf16 b[ROWS_Q];
  const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
  for (int r = 0; r < ROWS_Q; r++) {
    aie::vector<float, 32> S0 = aie::load_v<32>(S + r * BLK), S1 = aie::load_v<32>(S + r * BLK + 32);
    const int lm = t0 + r / GROUP + 1;
    S0 = aie::select(ninf, S0, aie::mask<32>::from_uint32(keep_bits(lm)));
    S1 = aie::select(ninf, S1, aie::mask<32>::from_uint32(keep_bits(lm - 32)));
    m[r] = aie::reduce_max(aie::max(S0, S1));
  }
  for (int i = 0; i < ROWS_Q; i += 32) {
    aie::accum<accfloat, 32> B;
    B.from_vector(aie::sub(aie::broadcast<float, 32>(BIAS0), aie::load_v<32>(m + i)));
    aie::store_v(b + i, B.to_vector<bf16>());
    aie::store_v((int16 *)cnt + i, aie::zeros<int16, 32>());
  }
  const uint16_t *bu = (const uint16_t *)b;
  for (int r = 0; r < ROWS_Q; r++) {
    aie::store_v((int16 *)xb + r * 32, aie::load_v<32>((const int16 *)TABLES.xrow + (r / GROUP) * 32));
    xb[r * 32] = bu[r];
  }
}

COLD bool rescale(float *y0, float *__restrict l, uint16_t *__restrict xb, uint16_t *__restrict cnt) {
  uint32_t any = 0;
  for (int i = 0; i < ROWS_Q; i += 32) {
    const aie::vector<float, 32> lv = aie::load_v<32>(l + i);
    const aie::mask<32> big = aie::lt(aie::broadcast<float, 32>(L_LIMIT), lv);
    const uint32_t bits = big.to_uint32();
    if (!bits) continue;
    any = bits;
    aie::store_v(l + i, aie::select(lv, aie::mul(lv, RESCALE).to_vector<float>(), big));
    for (int r = i; r < i + 32; r++) {
      if (!(bits >> (r - i) & 1)) continue;
      const int c = cnt[r];
      cnt[r] = c + (c < 31 - RS_LANE);
      xb[r * 32 + RS_LANE + c] = BF16_ONE;
      for (int t = 0; t < 2 * TILES; t++) {
        float *__restrict p = y0 + (t >> 1) * Y_WORDS + r * 64 + (t & 1) * 32;
        aie::store_v(p, aie::mul(aie::load_v<32>(p), RESCALE).to_vector<float>());
      }
    }
  }
  return any != 0;
}

COLD void mask_image(bf16 *__restrict img, const bf16 *__restrict tab, int key0, int t0) {
  for (int n = 0; n < BLK; n++) {
    const int d = key0 + n - t0, k = d < 0 ? 0 : d > TOKENS ? TOKENS : d;
    aie::store_v(img + n * 32, aie::load_v<32>(tab + k * 32));
  }
}

COLD void zero_after(bf16 *__restrict P, int valid) {
  const aie::vector<int16, 32> zero = aie::zeros<int16, 32>();
  for (int h = 0; h < 2; h++) {
    const int n = valid - 32 * h;
    if (n >= 32) continue;
    bf16 *__restrict p = P + h * HALF_ELEMS;
    const aie::vector<int16, 32> keep =
        aie::select(zero, aie::broadcast<int16, 32>(-1), aie::mask<32>::from_uint32(keep_bits(n)));
    for (int r = 0; r < ROWS_Q; r++)
      aie::store_v(p + r * 32, aie::bit_and(aie::load_v<32>(p + r * 32).cast_to<int16>(), keep).cast_to<bf16>());
  }
}

// Zero n_vec x 32 bf16 values
COLD void zero_vecs(bf16 *dst, int n_vec) {
  const auto z = aie::zeros<bf16, 32>();
  for (int i = 0; i < n_vec; ++i) aie::store_v(dst + i * 32, z);
}

// Dequantize nrows Q8_1 rows (sub-blocks sb0..sb0+n_sb-1) into dst with row stride row_step and sub-block stride sb_step.
// Rows with row_idx >= max_valid are zeroed (pass max_valid = nrows when all rows are valid).
// No restrict: safe for in-place gate dequant (d[0..7] is loaded before any store to that row).
COLD void deq_rows(const uint8_t *src, bf16 *dst, int nrows, int max_valid, int sb0, int n_sb, int row_step,
                   int sb_step) {
  for (int r = 0; r < nrows; ++r) {
    bf16 *out = dst + r * row_step;
    if (r >= max_valid) {
      zero_vecs(out, n_sb);
      continue;
    }
    const uint8_t *row = src + r * Q8_ROW_BYTES;
    const aie::vector<bf16, 8> dv = aie::load_v<8>(reinterpret_cast<const bf16 *>(row + 256));
    for (int s = 0; s < n_sb; ++s) {
      const int j = sb0 + s;
      const aie::vector<int8_t, 32> qv = aie::load_v<32>(reinterpret_cast<const int8_t *>(row + j * 32));
      const aie::vector<float, 32> qf = aie::to_float<float>(qv, 0);
      aie::store_v(out + s * sb_step, aie::to_vector<bf16>(aie::mul(qf, static_cast<float>(dv[j]))));
    }
  }
}

// Phase 1: dequantize K and dequantize+transpose V for all blocks of one KV head
COLD void phase1_kv(bf16 *eye32, int32_t *y_all, int32_t *p, int blocks, int kv_end, int r) {
  zero_vecs(eye32, 32);
  const bf16 one = bf16(1.0f);
  for (int i = 0; i < 32; ++i) eye32[i * 32 + i] = one;
  const int half = r & 1;
  const int pair_slot = r >> 1;
  bf16 *p_bf = reinterpret_cast<bf16 *>(p);
  bf16 *y_bf = reinterpret_cast<bf16 *>(y_all);
  const uint8_t *y_u8 = reinterpret_cast<const uint8_t *>(y_all);
  const uint8_t *p_in_u8 = reinterpret_cast<const uint8_t *>(p + GM_OFFSET);
  for (int w = 0; w < blocks / 2; ++w) {
    const int blk_key0 = (2 * w + pair_slot) * BLK;
    // 1. K block (Q8_1 in y_all[0..4608)): dequantize half into 2 slices of 16 rows
    release(y_all, CORE_LOCK_Q_PROD, 1);
    acquire_greater_equal(y_all, CORE_LOCK_Q_CONS, 1);
    for (int sl = 0; sl < 2; ++sl) {
      const int k0 = 32 * half + 16 * sl;
      deq_rows(y_u8 + k0 * Q8_ROW_BYTES, p_bf, 16, kv_end - (blk_key0 + k0), 0, 8, 256, 32);
      release(p, CORE_LOCK_O_CONS, 1);
      acquire_greater_equal(p, CORE_LOCK_O_DONE, 1);
    }
    // 2. V block (2 Q8_1 chunks in P + GM_OFFSET -> dequant d-half into y_bf -> transpose 2 tiles -> P)
    for (int ch = 0; ch < 2; ++ch) {
      release(p, CORE_LOCK_G_PROD, 1);
      acquire_greater_equal(p, CORE_LOCK_G_CONS, 1);
      deq_rows(p_in_u8, y_bf + 32 * ch * 128, 32, kv_end - (blk_key0 + 32 * ch), 4 * half, 4, 128, 32);
    }
    for (int dt = 0; dt < 2; ++dt) {
      const int d_off = 64 * dt;
      for (int jh = 0; jh < 2; ++jh) {
        const int k0 = 32 * jh;
        // Split 32 into 2x16 so Peano -Oz cannot compare 5-bit i0++ against 32 (wraps 31->0).
        for (int s = 0; s < 2; ++s) {
          for (int i = 0; i < 16; ++i) {
            const bf16 *r0 = y_bf + (k0 + 2 * i) * 128 + d_off + s * 32;
            insert_staging(v64bfloat16(aie::concat(aie::load_v<32>(r0), aie::load_v<32>(r0 + 128))), s * 16 + i);
          }
        }
        staging_to_matrix_m32x64bfloat16();
        for (int d = 0; d < 32; ++d) {
          v64accfloat t = mac_conf(*reinterpret_cast<const v32bfloat16 *>(eye32 + d * 32), v64accfloat{}, 1);
          aie::vector<bf16, 64> bv = aie::accum<accfloat, 64>(t).to_vector<bf16>();
          aie::store_v(p_bf + d * 64 + k0, bv.extract<32>(0));
          aie::store_v(p_bf + (d + 32) * 64 + k0, bv.extract<32>(1));
        }
      }
      release(p, CORE_LOCK_O_CONS, 1);
      acquire_greater_equal(p, CORE_LOCK_O_DONE, 1);
    }
  }
}

// Quantize 32 bf16 out rows in-place from p[0..32*256) -> Q8_1 in p[0..32*288).
// Buffer d/s until after j=0..7 so row 0 does not clobber src[j=4] at byte 256..287.
COLD void quant_out_inplace(uint8_t *p_bytes) {
  const bf16 *src = reinterpret_cast<const bf16 *>(p_bytes);
  const auto v127 = aie::broadcast<float, 32>(127.0f);
  const auto vneg127 = aie::broadcast<float, 32>(-127.0f);
  for (int r = 0; r < CHUNK_ROWS; ++r) {
    uint8_t *dst = p_bytes + r * Q8_ROW_BYTES;
    bf16 d_tmp[8], s_tmp[8];
    for (int j = 0; j < 8; ++j) {
      aie::accum<accfloat, 32> va;
      va.from_vector(aie::load_v<32>(src + r * 256 + j * 32));
      const aie::vector<float, 32> vf = va.to_vector<float>();
      const float amax = aie::reduce_max(aie::abs(vf));
      const bf16 d_b = bf16(amax * (1.0f / 127.0f));
      const float d_f = static_cast<float>(d_b);
      d_tmp[j] = d_b;
      const float inv_d = d_f == 0.0f ? 0.0f : aie::inv(d_f);
      const aie::vector<float, 32> qf =
          aie::max(vneg127, aie::min(v127, aie::mul(vf, inv_d).to_vector<float>()));
      const aie::vector<int8_t, 32> q8 = aie::to_fixed<int32>(qf, 0).pack<int16>().pack<int8_t>();
      aie::store_v(reinterpret_cast<int8_t *>(dst + j * 32), q8);
      s_tmp[j] = bf16(d_f * aie::reduce_add(aie::to_float<float>(q8, 0)));
    }
    aie::store_v(reinterpret_cast<bf16 *>(dst + 256), aie::load_v<8>(d_tmp));
    aie::store_v(reinterpret_cast<bf16 *>(dst + 272), aie::load_v<8>(s_tmp));
  }
}

}  // namespace

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" __attribute__((minsize)) void attn_prefill_q8_core(int32_t *q_i32, int32_t *y_all, int32_t *ol_i32,
                                                              int32_t *p_i32, int32_t *img_i32, int32_t *xb_i32,
                                                              int32_t *hdr, int32_t col, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  bf16 *const q = reinterpret_cast<bf16 *>(q_i32);
  float *const y0 = reinterpret_cast<float *>(y_all);
  uint16_t *const ol = reinterpret_cast<uint16_t *>(ol_i32);
  bf16 *const P = reinterpret_cast<bf16 *>(p_i32);
  bf16 *const img = reinterpret_cast<bf16 *>(img_i32);
  uint16_t *const xb = reinterpret_cast<uint16_t *>(xb_i32);
  const bf16 *const tab = reinterpret_cast<const bf16 *>(TABLES.tab);
  float *const l = reinterpret_cast<float *>(ol) + L_AT;
  uint16_t *const cnt = ol + CNT_AT;

  attn_hdr(hdr, PORT_K, HDR_PAIRS);
  if (row == 0) release(hdr, CORE_LOCK_HDR, 1);
  trace_sync0();
  aie::store_v(reinterpret_cast<bf16 *>(ol), aie::broadcast<bf16, 32>(bf16(1.0f)));
  const int pos = hdr[HDR_IDX_POS], L = hdr[HDR_IDX_L], blocks = hdr[HDR_IDX_BLOCKS];
  const int kv_end = pos + L;
  const int rounds = hdr[HDR_IDX_ROUNDS + col];
  const int per = hdr[HDR_IDX_PER];
  const int gs = hdr[HDR_IDX_GSTRIDE];
  const int tok0 = pos + (gs == 1 ? 0 : TOKENS * col);

  for (int h = hdr[HDR_IDX_HEADS]; h > 0; h--) {
    phase1_kv(q, y_all, p_i32, blocks, kv_end, row);

    const int32_t *len = hdr + HDR_IDX_LEN + K_CLASSES * col;
    for (int j = 0, left = 0, nb = 0; j < rounds; j++) {
      if (left == 0) nb = *len++ >> BLOCK_SHIFT, left = per;
      left--;
      const int t0 = tok0 + TOKENS * gs * (ROWS * j + row);
      // Acquire Q8_1 q into y_all[0..4608), dequantize directly into step-order bf16 Q
      release(y_all, CORE_LOCK_Q_PROD, 1);
      acquire_greater_equal(y_all, CORE_LOCK_Q_CONS, 1);
      deq_rows(reinterpret_cast<const uint8_t *>(y_all), q, ROWS_Q, ROWS_Q, 0, STEPS, 32, ROWS_Q * 32);

      zero_vecs(reinterpret_cast<bf16 *>(l), 4);
      int state = -1;
      for (int b0 = 0; b0 < nb; b0 += PASS) {
        for (int b = b0; b < b0 + PASS; b++) {
          const int key0 = BLK * b;
          bf16 *Pb = P + (b - b0) * 2 * HALF_ELEMS;
          attn_mm(q, PORT_K, reinterpret_cast<const float *>(Pb), reinterpret_cast<float *>(Pb), STEPS, 1, b == 0);
          if (b == 0) row_bias(reinterpret_cast<const float *>(P), xb, cnt, t0);
          if (key0 >= kv_end) {
            zero_after(Pb, 0);
            continue;
          }
          const int s = key0 + BLK - 1 <= t0 ? 0 : key0 > t0 + TOKENS - 1 ? 2 : 1;
          if (s != state || s == 1) mask_image(img, tab, key0, t0);
          state = s;
          attn_exp(Pb, reinterpret_cast<const bf16 *>(xb), img, Pb + HALF_ELEMS, SCORE_SCALE);
          if (key0 + BLK > kv_end) zero_after(Pb, kv_end - key0);
          attn_l(Pb, reinterpret_cast<float *>(ol));
        }
        auto pv_fn = b0 > 0 ? attn_pv : attn_mm;
        for (int t = 0; t < TILES; t++) {
          float *yt = y0 + t * Y_WORDS;
          pv_fn(P, PORT_V, yt, yt, 2 * PASS, b0 == 0, 1);
        }
        for (int i = 0; i < 6 && rescale(y0, l, xb, cnt); i++)
          ;
      }
      for (int chunk = 0; chunk < ROWS_Q / CHUNK_ROWS; chunk++) {
        release(P, CORE_LOCK_G_PROD, 1);
        acquire_greater_equal(P, CORE_LOCK_G_CONS, 1);
        deq_rows(reinterpret_cast<uint8_t *>(P) + GM_OFFSET * 4, P, CHUNK_ROWS, CHUNK_ROWS, 0, 8, 256, 32);
        for (int t = 0; t < TILES; t++)
          for (int hf = 0; hf < 2; hf++)
            attn_fin_asm(P + t * 64 + hf * 32, y0 + t * Y_WORDS + CHUNK_ROWS * chunk * 64 + hf * 32,
                         l + CHUNK_ROWS * chunk, CHUNK_ROWS);
        quant_out_inplace(reinterpret_cast<uint8_t *>(P));
        release(P, CORE_LOCK_O_CONS, 1);
        acquire_greater_equal(P, CORE_LOCK_O_DONE, 1);
      }
    }
  }
  trace_sync1();
}
