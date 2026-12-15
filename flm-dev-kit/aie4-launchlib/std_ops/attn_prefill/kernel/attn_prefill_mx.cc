// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
#include "attn_prefill_mx_params.hpp"
#include <aie_api/aie.hpp>
#include <stdint.h>

using namespace attn_prefill_mx_v;
using bf16 = bfloat16;

extern "C" {
void qk_mx64(const int8_t *q, const int8_t *kv0, const int8_t *kv1);
void attn_st_all(float *dst);
void attn_exp(bf16 *Pb, const float *bias_f, float scale);
void attn_tr_split(bf16 *Pb, const bf16 *one_hot32, bf16 *Pb_hi);
void attn_l(const bf16 *Pb, float *ones_l);
void deq_vt_half(const int8_t *v_half, const int8_t *eye, bf16 *out_even, bf16 *out_odd);
void pv_bf16_pass(const bf16 *P, const void *port, float *yt, int zero_init);
void zero_vec32(void *dst, int nvecs);
void drain_v_pass(const void *port);
void deq_mx_gate_asm(bf16 *o, const uint8_t *mx, const int8_t *eye);
void put_vt_chunk_asm(const int32_t *src, int active);
void put_out_mx33_asm(const bf16 *P);
void attn_fin_asm(bf16 *g, const float *y, const float *l, int n);
}

__asm__(".include \"asm_mx/attn_asm.s\"");
__asm__(".include \"asm_row/fin_asm.s\"");

namespace {

struct OneHot32 { uint16_t w[32 * 32]; };
constexpr OneHot32 make_one_hot32() {
  OneHot32 t{};
  for (int i = 0; i < 32; i++) t.w[i * 32 + i] = 0x3f80;
  return t;
}
alignas(aie::vector_decl_align) const OneHot32 ONE_HOT32 = make_one_hot32();

inline __attribute__((always_inline)) uint32_t keep_rows_bits(int skip) {
  return skip <= 0 ? ~0u : skip >= 32 ? 0u : ~((1u << skip) - 1u);
}



__attribute__((noinline, minsize)) void zero_i32(int32_t *__restrict p, int n) {
  for (int i = 0; i < n; i++) p[i] = 0;
}

inline __attribute__((always_inline)) void zero_tail_mx(int8_t *kv_half, int valid) {
  zero_i32((int32_t *)kv_half + valid * MX_POP_WORDS, (BLK - valid) * MX_POP_WORDS);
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

__attribute__((noinline, minsize)) void init_bias_b0(const float *__restrict st_all, float *__restrict bias_f,
                                                     int t0, int kv_end) {
  const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
  aie::vector<float, 32> m0 = ninf, m1 = ninf;
  const int lim_k = kv_end < BLK ? kv_end : BLK;
  const int end_k = (t0 + TOKENS < lim_k) ? (t0 + TOKENS) : lim_k;
#pragma clang loop unroll(disable)
  for (int k = 0; k < end_k; k++) {
    aie::vector<float, 32> v0 = aie::load_v<32>(st_all + k * 64);
    aie::vector<float, 32> v1 = aie::load_v<32>(st_all + k * 64 + 32);
    if (k > t0) {
      const int first_r = (k - t0) * GROUP;
      v0 = aie::select(ninf, v0, aie::mask<32>::from_uint32(keep_rows_bits(first_r)));
      v1 = aie::select(ninf, v1, aie::mask<32>::from_uint32(keep_rows_bits(first_r - 32)));
    }
    m0 = aie::max(m0, v0);
    m1 = aie::max(m1, v1);
  }
  const aie::vector<float, 32> ebias = aie::broadcast<float, 32>(EXP2_BIAS);
  aie::store_v(bias_f, aie::msc(aie::accum<accfloat, 32>(ebias), m0, SCORE_SCALE).to_vector<float>());
  aie::store_v(bias_f + 32, aie::msc(aie::accum<accfloat, 32>(ebias), m1, SCORE_SCALE).to_vector<float>());
}

__attribute__((noinline, minsize)) void mask_pt_rows(bf16 *__restrict Pb, int key0, int t0, int kv_end) {
  const aie::vector<uint16, 32> z = aie::zeros<uint16, 32>();
  uint16 *__restrict p = (uint16 *)Pb;
#pragma clang loop unroll(disable)
  for (int k = 0; k < BLK; k++, p += 32) {
    const int key = key0 + k;
    if (key <= t0 && key < kv_end)
      continue;
    const int first_r = (key >= kv_end) ? ROWS_Q : (key - t0) * GROUP;
#pragma clang loop unroll(disable)
    for (int h = 0; h < 2; h++)
      aie::store_v(p + h * HALF_ELEMS,
                   aie::select(z, aie::load_v<32>(p + h * HALF_ELEMS),
                               aie::mask<32>::from_uint32(keep_rows_bits(first_r - 32 * h))));
  }
}

/// Softmax dynamic range guard: any row with l > L_LIMIT scales y and l by 2^-32 and shifts bias_f by -32.0f.
__attribute__((noinline, minsize)) bool rescale(float *const *y, float *__restrict l, float *__restrict bias_f) {
  const aie::vector<float, 32> lim = aie::broadcast<float, 32>(L_LIMIT);
  const uint32_t b0 = aie::lt(lim, aie::load_v<32>(l)).to_uint32();
  const uint32_t b1 = aie::lt(lim, aie::load_v<32>(l + 32)).to_uint32();
  if (!(b0 | b1))
    return false;
  for (int r = 0; r < ROWS_Q; r++) {
    const uint32_t bits = r < 32 ? b0 : b1;
    if (!((bits >> (r & 31)) & 1u))
      continue;
    l[r] *= RESCALE;
    bias_f[r] -= RESCALE_LOG2;
    for (int t = 0; t < 2 * TILES; t++) {
      float *__restrict p = y[t >> 1] + r * 64 + (t & 1) * 32;
      aie::store_v(p, aie::mul(aie::load_v<32>(p), RESCALE).to_vector<float>());
    }
  }
  return true;
}

/// Phase 1: dequantize + transpose MX33 V blocks of column `col` across all 4 cores (2 cores per block).
inline __attribute__((always_inline)) void dequant_vt(int8_t *kv0, int8_t *kv1, float *y0, float *y1,
                                                      const int8_t *eye, int cnt, int kv_end, int col, int row) {
  const int own = (unsigned)row >> 1;
  int8_t *const kv_mine = (row & 1) ? kv1 : kv0;
  const int total = KV_HEADS * cnt;
  int h_rem = cnt, blk = col;
  for (int g = 0; g < total; g += DQ_GROUP) {
    const int n = (total - g < DQ_GROUP) ? 1 : DQ_GROUP;
    int my_valid = 0;
    for (int bi = 0; bi < n; bi++) {
      const int valid = kv_end - BLK * blk;
      blk += COLS;
      if (--h_rem == 0) {
        h_rem = cnt;
        blk = col;
      }
      acquire_greater_equal(kv0, CORE_LOCK_KV_CONS, 2);
      if (bi == own) {
        my_valid = valid;
        if (valid > 0) {
          if (valid < BLK)
            zero_tail_mx(kv_mine, valid);
          deq_vt_half(kv_mine, eye, (bf16 *)y0, (bf16 *)y1);
        }
      }
      release(kv0, CORE_LOCK_KV_PROD, 2);
    }
    put_vt_chunk_asm((const int32_t *)y0, my_valid > 0);
    put_vt_chunk_asm((const int32_t *)y1, my_valid > 0);
  }
}

/// No gate: out = y / l, CHUNK_ROWS rows from row0, into o (bf16 [row][HEAD_DIM], the P buffer).
__attribute__((noinline, minsize, unused)) void finalize_plain(bf16 *__restrict o, float *const *y, const float *__restrict l,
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

inline __attribute__((always_inline)) void run_qk_softmax_blk(const int8_t *q, int8_t *kv0, int8_t *kv1, bf16 *P,
                                                              float *bl, int b, int t0, int kv_end) {
  bf16 *const Pb = P + (b & 1) * (ROWS_Q * BLK);
  const int key0 = BLK * b, valid = kv_end - key0;
  const int last_tok = (t0 + TOKENS - 1 < kv_end) ? (t0 + TOKENS - 1) : (kv_end - 1);
  acquire_greater_equal(kv0, CORE_LOCK_KV_CONS, 2);
  if (valid <= 0 || key0 > last_tok) {
    release(kv0, CORE_LOCK_KV_PROD, 2);
    zero_vec32(Pb, (ROWS_Q * BLK) / 64);
    return;
  }
  if (valid < BLK) {
    zero_tail_mx(kv0, valid);
    zero_tail_mx(kv1, valid);
  }
  qk_mx64(q, kv0, kv1);
  release(kv0, CORE_LOCK_KV_PROD, 2);

  if (b == 0) {
    attn_st_all((float *)P);
    init_bias_b0((const float *)P, bl, t0, kv_end);
  }
  attn_exp(Pb, bl, SCORE_SCALE);
  if ((key0 + BLK - 1 > t0) || (valid < BLK))
    mask_pt_rows(Pb, key0, t0, kv_end);
  attn_tr_split(Pb, (const bf16 *)ONE_HOT32.w, Pb + HALF_ELEMS);
  attn_l(Pb, bl + 64);
}

} // namespace

extern "C" __attribute__((minsize)) void attn_prefill_mx_init(int32_t *eye_i32) {
  int8_t *eye = (int8_t *)eye_i32;
  zero_vec32(eye_i32, EYE_WORDS / 32);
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
                                                              const int32_t *eyei, float *bl, int32_t *hdr,
                                                              int32_t col, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  int8_t *const q = (int8_t *)qi;
  int8_t *const kv0 = (int8_t *)kv0i;
  int8_t *const kv1 = (int8_t *)kv1i;
  float *const y[4] = {y0, y1, y2, y3};
  bf16 *const P = (bf16 *)Pi;
  const int8_t *const eye = (const int8_t *)eyei;
  float *const bias_f = bl;
  float *const ones_l = bl + 64;
  float *const l = bl + 96;
  aie::store_v((int32 *)ones_l, aie::broadcast<int32, 32>(0x3f803f80));

  // Header block: 1 MX33 block arrives on CT_S2MM_KV (2 half-blocks kv0, kv1). kv0 holds the 64 header words.
  acquire_greater_equal(kv0, CORE_LOCK_KV_CONS, 2);
#pragma clang loop unroll(disable)
  for (int i = 0; i < HDR_BUF_WORDS; i++)
    hdr[i] = kv0i[(i >> 5) * MX_POP_WORDS + (i & 31)];
  release(kv0, CORE_LOCK_KV_PROD, 2);
  if (row == 0)
    release(hdr, CORE_LOCK_HDR, 1);

  trace_sync0();
  const int pos = hdr[HDR_IDX_POS], L = hdr[HDR_IDX_L];
  const int kv_end = pos + L;
  const int rounds = hdr[HDR_IDX_ROUNDS + col];
  const int per = hdr[HDR_IDX_PER];
  const int gs = hdr[HDR_IDX_GSTRIDE];
  const int tok0 = pos + (gs == 1 ? 0 : TOKENS * col);
  const int dq_cnt = hdr[HDR_IDX_DQ_CNT + col];

  // Phase 1: dequantize + transpose MX33 V -> bf16 V^T in scratch
  dequant_vt(kv0, kv1, y0, y1, eye, dq_cnt, kv_end, col, row);

  // Phase 2: attention rounds (K directly as MX33 on CT_S2MM_KV, V^T as bf16 stream on PORT_V)
  for (int h = hdr[HDR_IDX_HEADS]; h > 0; h--) {
    if (rounds)
      release(q, CORE_LOCK_Q_PROD, 1);
    const int32_t *vlen_ptr = hdr + HDR_IDX_VLEN + K_CLASSES * col;
    for (int j = 0, left = 0, nb = 0; j < rounds; j++) {
      if (left == 0)
        nb = *vlen_ptr++ >> BLOCK_SHIFT, left = per;
      left--;
      const int t0 = tok0 + TOKENS * gs * (ROWS * j + row);
      acquire_greater_equal(q, CORE_LOCK_Q_CONS, 1);

      const int valid_rows = kv_end <= t0 ? 0 : (kv_end - t0 < TOKENS ? (kv_end - t0) * GROUP : ROWS_Q);
      if (valid_rows > 0)
        repack_q_mx33(qi, Pi, valid_rows);
      const int last_tok = valid_rows == 0 ? -1 : ((t0 + TOKENS - 1 < kv_end) ? (t0 + TOKENS - 1) : (kv_end - 1));

      zero_vec32(l, 2);

      for (int b0 = 0; b0 < nb; b0 += PASS) {
        if (BLK * b0 >= kv_end || BLK * b0 > last_tok) {
          for (int bi = 0; bi < PASS; bi++) {
            acquire_greater_equal(kv0, CORE_LOCK_KV_CONS, 2);
            release(kv0, CORE_LOCK_KV_PROD, 2);
          }
          drain_v_pass((const void *)PORT_V);
          continue;
        }
#pragma clang loop unroll(disable)
        for (int bi = 0; bi < PASS; bi++)
          run_qk_softmax_blk(q, kv0, kv1, P, bl, b0 + bi, t0, kv_end);

#pragma clang loop unroll(disable)
        for (int t = 0; t < TILES; t++)
          pv_bf16_pass(P, (const void *)PORT_V, y[t], b0 == 0);

        if (valid_rows > 0) {
          for (int it = 0; it < 6 && rescale(y, l, bias_f); it++)
            ;
        }
      }

      if (j + 1 < rounds)
        release(q, CORE_LOCK_Q_PROD, 1);
      for (int chunk = 0; chunk < ROWS_Q / CHUNK_ROWS; chunk++) {
        const bool active_chunk = (chunk * CHUNK_ROWS < valid_rows);
        if constexpr (HAS_GATE) {
          release(P, CORE_LOCK_G_PROD, 1);
          acquire_greater_equal(P, CORE_LOCK_G_CONS, 1);
          if (active_chunk) {
            deq_mx_gate_asm(P, (const uint8_t *)P + 4 * GM_OFFSET, eye);
#pragma clang loop unroll(disable)
            for (int t = 0; t < TILES; t++) {
#pragma clang loop unroll(disable)
              for (int hf = 0; hf < 2; hf++)
                attn_fin_asm(P + t * 64 + 32 * hf, y[t] + CHUNK_ROWS * chunk * 64 + 32 * hf, l + CHUNK_ROWS * chunk, CHUNK_ROWS);
            }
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