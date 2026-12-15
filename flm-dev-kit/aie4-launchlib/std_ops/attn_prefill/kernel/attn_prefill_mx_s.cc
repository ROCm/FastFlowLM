//===- attn_prefill_mx_s.cc - native MX33 prefill attention, 64 q rows a core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Single-phase on-chip MX33 prefill attention (no DDR dequant pass, no DDR V^T scratch).
// K and V stream directly as MX33 half-blocks (64 keys x 132 B = 8448 B) into L1 kv0 / kv1.
// QK^T runs on the m64x64mxint8 MMAC (qk_mx64), softmax + transpose runs in registers,
// and PV transposes MX33 V on the fly via the 64x64 MX identity into m32x64bfloat16 MMACs (fv_pv64_m).
//
//===----------------------------------------------------------------------===//

#include "attn_prefill_mx_s_params.hpp"

#include <aie_api/aie.hpp>
#include <stdint.h>

using namespace attn_prefill_mx_s;
using bf16 = bfloat16;

extern "C" {
void qk_mx64(const int8_t *q, const int8_t *kv0, const int8_t *kv1);
void attn_st_ab(float *dst, int which_b);
void attn_ld_ab(const float *src, int which_b);
void attn_exp(bf16 *Pb, const float *bias_f, float scale);
void attn_tr(bf16 *Pb, const bf16 *one_hot32);
void fv_pv64_m(const int8_t *v_half, const int8_t *eye_ih, const bf16 *P_blk, float *save_1k, int zero_init);
void deq_mx_gate_asm(bf16 *o, const uint8_t *mx, const int8_t *eye);
void put_out_mx33_asm(const bf16 *P);
void attn_fin_asm(bf16 *g, const float *y, const float *l, int n);
}

__asm__(".include \"asm_mx/attn_asm_s.s\"");
__asm__(".include \"asm_row/fin_asm.s\"");

namespace {

struct OneHot32 {
  uint16_t w[32 * 32];
};
constexpr OneHot32 make_one_hot32() {
  OneHot32 t{};
  for (int i = 0; i < 32; i++)
    t.w[i * 32 + i] = 0x3f80;
  return t;
}
alignas(aie::vector_decl_align) const OneHot32 ONE_HOT32 = make_one_hot32();

inline __attribute__((always_inline)) uint32_t keep_rows_bits(int skip) {
  return skip <= 0 ? ~0u : skip >= 32 ? 0u : ~((1u << skip) - 1u);
}

/// Zero keys valid .. 63 in an L1 MX33 half-block (33 int32 words per key) so E=255 stale cache rows become 0.
__attribute__((noinline, minsize)) void zero_tail_mx(int8_t *__restrict kv_half, int valid) {
  int32_t *__restrict p = (int32_t *)kv_half;
  int i = valid * MX_POP_WORDS;
  const int end = BLK * MX_POP_WORDS;
  for (; i & 15; i++)
    p[i] = 0;
  const aie::vector<int32, 16> z = aie::zeros<int32, 16>();
  for (; i + 16 <= end; i += 16)
    aie::store_v(p + i, z);
}

/// Repack L1 MX33 Q from [half=0..1][row=0..63][132 B] into [step=0..3][row=0..63][66 B], zeroing rows >= valid_rows.
__attribute__((noinline, minsize)) void repack_q_mx33(int32_t *__restrict qi, int32_t *__restrict tmp, int valid_rows) {
  for (int h = 0; h < 2; h++) {
    uint32_t *__restrict base = (uint32_t *)(qi + h * MX_HALF_WORDS);
    const uint32_t *__restrict w = base;
    uint32_t *__restrict d0 = (uint32_t *)tmp;
    uint32_t *__restrict d1 = (uint32_t *)(tmp + QM_STEP_WORDS);
#pragma clang loop unroll(disable)
    for (int p = 0; p < ROWS_Q / 2; p++, w += 66, d0 += 33, d1 += 33) {
      const uint32_t mask = (2 * p < valid_rows) ? 0xffffffffu : 0u;
#pragma clang loop unroll(disable)
      for (int k = 0; k < 16; k++) {
        d0[k] = w[k] & mask;
        d0[17 + k] = ((w[33 + k] >> 16) | (w[34 + k] << 16)) & mask;
        d1[k] = ((w[16 + k] >> 16) | (w[17 + k] << 16)) & mask;
        d1[17 + k] = w[50 + k] & mask;
      }
      d0[16] = ((w[16] & 0xffffu) | (w[33] << 16)) & mask;
      d1[16] = ((w[32] >> 16) | (w[49] & 0xffff0000u)) & mask;
    }
    const int32_t *__restrict s = tmp;
    int32_t *__restrict dst = (int32_t *)base;
#pragma clang loop unroll(disable)
    for (int i = 0; i < MX_HALF_WORDS; i += 32)
      aie::store_v(dst + i, aie::load_v<32>(s + i));
  }
}

/// Mask invisible / stale keys in S_T to NEG_INF, and on block 0 compute bias_f[0..63] = EXP2_BIAS - SCORE_SCALE * max.
__attribute__((noinline, minsize)) void mask_or_init_block(float *__restrict st_tmp, float *__restrict bias_f, int key0,
                                                           int t0, int kv_end, bool is_b0, bool need_mask) {
  const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
  aie::vector<float, 32> m0 = ninf, m1 = ninf;
  for (int wb = 0; wb < 2; wb++) {
    const int kh0 = key0 + 32 * wb;
    if (!is_b0 && kh0 + 31 <= t0 && kh0 + 32 <= kv_end)
      continue;
    attn_st_ab(st_tmp, wb);
    for (int k = 0; k < 32; k++) {
      const int key = kh0 + k;
      if (!is_b0 && key <= t0 && key < kv_end)
        continue;
      aie::vector<float, 32> v0 = aie::load_v<32>(st_tmp + k * 64);
      aie::vector<float, 32> v1 = aie::load_v<32>(st_tmp + k * 64 + 32);
      if (need_mask) {
        const int first_r = key >= kv_end ? ROWS_Q : (key <= t0 ? 0 : (key - t0) * GROUP);
        v0 = aie::select(ninf, v0, aie::mask<32>::from_uint32(keep_rows_bits(first_r)));
        v1 = aie::select(ninf, v1, aie::mask<32>::from_uint32(keep_rows_bits(first_r - 32)));
        aie::store_v(st_tmp + k * 64, v0);
        aie::store_v(st_tmp + k * 64 + 32, v1);
      }
      if (is_b0) {
        m0 = aie::max(m0, v0);
        m1 = aie::max(m1, v1);
      }
    }
    if (need_mask)
      attn_ld_ab(st_tmp, wb);
  }
  if (is_b0) {
    const aie::vector<float, 32> ebias = aie::broadcast<float, 32>(EXP2_BIAS);
    aie::store_v(bias_f, aie::msc(aie::accum<accfloat, 32>(ebias), m0, SCORE_SCALE).to_vector<float>());
    aie::store_v(bias_f + 32, aie::msc(aie::accum<accfloat, 32>(ebias), m1, SCORE_SCALE).to_vector<float>());
  }
}

/// Accumulate l[0..63] += sum_{k=0..63} float(P_T[rh, k, 0..31]) in fp32 before P_T is transposed in place.
__attribute__((noinline)) void sum_pt_to_l(const bf16 *__restrict pt, float *__restrict l) {
  for (int rh = 0; rh < 2; rh++) {
    aie::vector<float, 32> s0 = aie::load_v<32>(l + 32 * rh);
    aie::vector<float, 32> s1 = aie::zeros<float, 32>(), s2 = s1, s3 = s1;
    const bf16 *p = pt + rh * (BLK * 32);
    for (int k = 0; k < BLK; k += 4, p += 128) {
      aie::accum<accfloat, 32> a0, a1, a2, a3;
      a0.from_vector(aie::load_v<32>(p));
      a1.from_vector(aie::load_v<32>(p + 32));
      a2.from_vector(aie::load_v<32>(p + 64));
      a3.from_vector(aie::load_v<32>(p + 96));
      s0 = aie::add(s0, a0.to_vector<float>());
      s1 = aie::add(s1, a1.to_vector<float>());
      s2 = aie::add(s2, a2.to_vector<float>());
      s3 = aie::add(s3, a3.to_vector<float>());
    }
    aie::store_v(l + 32 * rh, aie::add(aie::add(s0, s1), aie::add(s2, s3)));
  }
}

/// Softmax dynamic range guard: any row with l > L_LIMIT scales y and l by 2^-32 and shifts bias_f by -32.0f.
__attribute__((noinline, minsize)) bool rescale(float *const *y, float *__restrict l, float *__restrict bias_f) {
  uint32_t any = 0;
  const aie::vector<float, 32> lim = aie::broadcast<float, 32>(L_LIMIT);
  const aie::vector<float, 32> step = aie::broadcast<float, 32>(RESCALE_LOG2);
  for (int i = 0; i < ROWS_Q; i += 32) {
    const aie::vector<float, 32> lv = aie::load_v<32>(l + i);
    const aie::mask<32> big = aie::lt(lim, lv);
    const uint32_t bits = big.to_uint32();
    if (!bits)
      continue;
    any |= bits;
    aie::store_v(l + i, aie::select(lv, aie::mul(lv, RESCALE).to_vector<float>(), big));
    const aie::vector<float, 32> bv = aie::load_v<32>(bias_f + i);
    aie::store_v(bias_f + i, aie::select(bv, aie::sub(bv, step), big));
    for (int lane = 0; lane < 32; lane++) {
      if (!(bits >> lane & 1))
        continue;
      const int r = i + lane;
      for (int t = 0; t < 2 * TILES; t++) {
        float *__restrict p = y[t / 2] + r * 64 + (t & 1) * 32;
        aie::store_v(p, aie::mul(aie::load_v<32>(p), RESCALE).to_vector<float>());
      }
    }
  }
  return any != 0;
}

/// Reorder fv_pv64_m output lanes [even: d+0..31, odd: d+64..95] into contiguous [d+0..63] and [d+64..127] once a round.
__attribute__((noinline)) void unzip_y_tiles(float *const *y) {
  for (int m = 0; m < 2; m++) {
    float *__restrict ye = y[2 * m], *__restrict yo = y[2 * m + 1];
    for (int r = 0; r < ROWS_Q; r++) {
      const aie::vector<float, 64> v0 = aie::load_v<64>(ye + r * 64);
      const aie::vector<float, 64> v1 = aie::load_v<64>(yo + r * 64);
      aie::store_v(ye + r * 64, aie::filter_even(v0, 1));
      aie::store_v(ye + r * 64 + 32, aie::filter_even(v1, 1));
      aie::store_v(yo + r * 64, aie::filter_odd(v0, 1));
      aie::store_v(yo + r * 64 + 32, aie::filter_odd(v1, 1));
    }
  }
}

/// No gate: out = y / l, CHUNK_ROWS rows from row0, into o (bf16 [row][HEAD_DIM], the P buffer).
__attribute__((noinline, unused)) void finalize_plain(bf16 *__restrict o, float *const *y, const float *__restrict l,
                                                      int row0) {
  const aie::vector<int32, 32> magic = aie::broadcast<int32, 32>((int32)0xFEF311C7);
  for (int r = 0; r < CHUNK_ROWS; r++) {
    const aie::vector<float, 32> D = aie::broadcast<float, 32>(-l[row0 + r]);
    aie::vector<float, 32> R = aie::sub(magic, D.cast_to<int32>()).cast_to<float>();
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const aie::vector<float, 32> T = aie::add(aie::mul(D, R).to_vector<float>(), 2.0f);
      R = aie::mul(R, T).to_vector<float>();
    }
    for (int t = 0; t < HEAD_DIM / 64; t++) {
      const float *__restrict py = y[t] + (row0 + r) * 64;
      bf16 *__restrict po = o + r * HEAD_DIM + t * 64;
      const aie::accum<accfloat, 32> O0 = aie::mul(aie::load_v<32>(py), R);
      const aie::accum<accfloat, 32> O1 = aie::mul(aie::load_v<32>(py + 32), R);
      aie::store_v(po, O0.to_vector<bf16>());
      aie::store_v(po + 32, O1.to_vector<bf16>());
    }
  }
}

} // namespace

extern "C" __attribute__((minsize)) void attn_prefill_mx_init(int32_t *eye_i32) {
  int8_t *eye = (int8_t *)eye_i32;
  for (int i = 0; i < EYE_WORDS * 4 / 64; i++)
    aie::store_v(eye + 64 * i, aie::zeros<int8_t, 64>());
  for (int n = 0; n < 64; n++) {
    uint8_t *b = (uint8_t *)eye + n * 66 + (n >> 5) * 33;
    b[0] = 127;
    b[1 + (n & 31)] = 64;
  }
}

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" __attribute__((minsize)) void attn_prefill_mx_core(int32_t *qi, int32_t *kv0i, int32_t *kv1i, float *y0,
                                                              float *y1, float *y2, float *y3, int32_t *Pi,
                                                              const int32_t *eyei, float *sv, float *bl, int32_t *hdr,
                                                              int32_t col, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  int8_t *const q = (int8_t *)qi;
  int8_t *const kv0 = (int8_t *)kv0i;
  int8_t *const kv1 = (int8_t *)kv1i;
  float *const y[4] = {y0, y1, y2, y3};
  bf16 *const P = (bf16 *)Pi;
  const int8_t *const eye = (const int8_t *)eyei;
  float *const bias_f = bl;
  float *const l = bl + ROWS_Q;

  // Header pass: 8 half-blocks arrive on CT_S2MM_KV (4 from SHIM_K, 4 from SHIM_V). Half 0 holds the 64 header words.
  acquire_greater_equal(kv0, CORE_LOCK_KV_CONS, 1);
  aie::store_v(hdr, aie::load_v<32>((const int32_t *)kv0));
  for (int i = 0; i < 32; i++)
    hdr[32 + i] = kv0i[33 + i];
  release(kv0, CORE_LOCK_KV_PROD, 1);
  if (row == 0)
    release(hdr, CORE_LOCK_HDR, 1);
  for (int i = 1; i < 8; i++) {
    int8_t *hb = (i & 1) ? kv1 : kv0;
    acquire_greater_equal(hb, CORE_LOCK_KV_CONS, 1);
    release(hb, CORE_LOCK_KV_PROD, 1);
  }

  trace_sync0();
  const int pos = hdr[HDR_IDX_POS], L = hdr[HDR_IDX_L];
  const int kv_end = pos + L;
  const int rounds = hdr[HDR_IDX_ROUNDS + col];
  const int per = hdr[HDR_IDX_PER];
  const int gs = hdr[HDR_IDX_GSTRIDE];
  const int tok0 = pos + (gs == 1 ? 0 : TOKENS * col);

  for (int h = hdr[HDR_IDX_HEADS]; h > 0; h--) {
    if (rounds)
      release(q, CORE_LOCK_Q_PROD, 1);
    const int32_t *nb_ptr = hdr + HDR_IDX_NB + K_CLASSES * col;
    for (int j = 0, left = 0, nb = 0; j < rounds; j++) {
      if (left == 0)
        nb = *nb_ptr++, left = per;
      left--;
      const int t0 = tok0 + TOKENS * gs * (ROWS * j + row);
      acquire_greater_equal(q, CORE_LOCK_Q_CONS, 1);

      const int valid_rows = kv_end <= t0 ? 0 : (kv_end - t0 < TOKENS ? (kv_end - t0) * GROUP : ROWS_Q);
      if (valid_rows > 0)
        repack_q_mx33(qi, Pi, valid_rows);
      const int last_tok = valid_rows == 0 ? -1 : ((t0 + TOKENS - 1 < kv_end) ? (t0 + TOKENS - 1) : (kv_end - 1));

      aie::store_v(l, aie::zeros<float, 32>());
      aie::store_v(l + 32, aie::zeros<float, 32>());

      for (int b0 = 0; b0 < nb; b0 += PASS) {
        // 1. QK^T + Softmax + Transpose for the PASS = 2 blocks of this pass
        for (int bi = 0; bi < PASS; bi++) {
          const int b = b0 + bi, key0 = BLK * b, valid = kv_end - key0;
          bf16 *const Pb = P + bi * (ROWS_Q * BLK);

          acquire_greater_equal(kv0, CORE_LOCK_KV_CONS, 2);
          if (valid <= 0 || key0 > last_tok) {
            release(kv0, CORE_LOCK_KV_PROD, 2);
            continue;
          }
          if (valid < BLK) {
            zero_tail_mx(kv0, valid);
            zero_tail_mx(kv1, valid);
          }
          qk_mx64(q, kv0, kv1);
          release(kv0, CORE_LOCK_KV_PROD, 2);

          const bool need_mask = (key0 + BLK - 1 > t0) || (valid < BLK);
          if (b == 0 || need_mask)
            mask_or_init_block((float *)Pb, bias_f, key0, t0, kv_end, b == 0, need_mask);

          attn_exp(Pb, bias_f, SCORE_SCALE);
          sum_pt_to_l(Pb, l);
          attn_tr(Pb, (const bf16 *)ONE_HOT32.w);
        }

        // 2. PV for the PASS = 2 blocks: for each m in (0, 1), kv0 holds V(b0, m) and kv1 holds V(b0+1, m)
        const int valid0 = kv_end - BLK * b0, valid1 = kv_end - BLK * (b0 + 1);
        const bool has_b0 = (valid0 > 0) && (BLK * b0 <= last_tok);
        const bool has_b1 = (valid1 > 0) && (BLK * (b0 + 1) <= last_tok);

        for (int m = 0; m < 2; m++) {
          acquire_greater_equal(kv0, CORE_LOCK_KV_CONS, 1);
          if (!has_b0 && !has_b1) {
            release(kv0, CORE_LOCK_KV_PROD, 1);
            acquire_greater_equal(kv1, CORE_LOCK_KV_CONS, 1);
            release(kv1, CORE_LOCK_KV_PROD, 1);
            if (b0 == 0 && valid_rows > 0) {
              const aie::vector<float, 32> z = aie::zeros<float, 32>();
              for (int ih = 0; ih < 2; ih++)
                for (int i = 0; i < Y_WORDS; i += 32)
                  aie::store_v(y[2 * m + ih] + i, z);
            }
            continue;
          }
          if (has_b0 && valid0 < BLK)
            zero_tail_mx(kv0, valid0);

          for (int ih = 0; ih < 2; ih++) {
            float *const yt = y[2 * m + ih];
            const int8_t *const e_ih = eye + ih * 32 * 66;
            if (b0 > 0) {
              attn_ld_ab(yt, 0);
              attn_ld_ab(yt + 2048, 1);
            }
            int zinit = (b0 == 0) ? 1 : 0;
            if (has_b0) {
              fv_pv64_m(kv0, e_ih, P, sv, zinit);
              zinit = 0;
            }
            if (ih == 0) {
              acquire_greater_equal(kv1, CORE_LOCK_KV_CONS, 1);
              if (has_b1 && valid1 < BLK)
                zero_tail_mx(kv1, valid1);
            } else {
              release(kv0, CORE_LOCK_KV_PROD, 1);
            }
            if (has_b1)
              fv_pv64_m(kv1, e_ih, P + (ROWS_Q * BLK), sv, zinit);
            if (ih == 1)
              release(kv1, CORE_LOCK_KV_PROD, 1);
            attn_st_ab(yt, 0);
            attn_st_ab(yt + 2048, 1);
          }
        }

        if (valid_rows > 0) {
          const aie::vector<float, 32> lim = aie::broadcast<float, 32>(L_LIMIT);
          if (aie::lt(lim, aie::max(aie::load_v<32>(l), aie::load_v<32>(l + 32))).to_uint32()) {
            for (int it = 0; it < 6 && rescale(y, l, bias_f); it++)
              ;
          }
        }
      }

      if (j + 1 < rounds)
        release(q, CORE_LOCK_Q_PROD, 1);
      if (valid_rows > 0)
        unzip_y_tiles(y);
      for (int chunk = 0; chunk < ROWS_Q / CHUNK_ROWS; chunk++) {
        const bool active_chunk = (chunk * CHUNK_ROWS < valid_rows);
        if constexpr (HAS_GATE) {
          release(P, CORE_LOCK_G_PROD, 1);
          acquire_greater_equal(P, CORE_LOCK_G_CONS, 1);
          if (active_chunk) {
            deq_mx_gate_asm(P, (const uint8_t *)P + 4 * GM_OFFSET, eye);
            for (int t = 0; t < TILES; t++)
              for (int hf = 0; hf < 2; hf++)
                attn_fin_asm(P + t * 64 + hf * 32, y[t] + CHUNK_ROWS * chunk * 64 + hf * 32, l + CHUNK_ROWS * chunk,
                             CHUNK_ROWS);
          }
        } else if (active_chunk) {
          finalize_plain(P, y, l, CHUNK_ROWS * chunk);
        }
        put_out_mx33_asm(P);
      }
    }
  }
  trace_sync1();
}
