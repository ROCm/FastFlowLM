//===- dqmm_q8_cvt.hpp - dqmm_q8_1: Q4_K -> bf16 W + Q8_1 epilogues -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Include inside an anonymous namespace after `using namespace <params>;`.
// Dequantizes Q4_K -> bf16 W[8][64][32] via dq_scales.s + dq_words.s (preserving dma0..31/dmb0..31),
// and quantizes 64-col plain or 32-col GLU bf16 sub-panels into packed 288 B Q8_1 groups.
//===----------------------------------------------------------------------===//

#pragma once

constexpr float PICK_SCALE = 0x1p120f;

struct GluTbl {
  float v[4 * 32];
};
constexpr GluTbl glu_tbl() {
  GluTbl t{};
  for (int i = 0; i < 32; i++)
    t.v[i] = 24.0f / 17.0f, t.v[32 + i] = 2.0f, t.v[64 + i] = 1.0f, t.v[96 + i] = -0.0f;
  return t;
}
alignas(128) constexpr GluTbl GLU_TBL = glu_tbl();

extern "C" void mx_glus_bf16(const bf16 *gu, const float *tbl, bf16 *h, int rows);
extern "C" void put_n64_ms(const void *src, int n_vecs64, int tlast);
extern "C" void dq_scales(const uint8 *qw, bf16 *a_s_p256, float *c_s, const bf16 *pick, uint8 *spill);
extern "C" void dq_words(bf16 *W, const uint8 *qs, const bf16 *a_s, const float *c_s);
extern "C" void q8_quant_w(bf16 *W_bf, float *dw_out, float *inv_tmp, int ng, int m_sub);
extern "C" void q8_quant_sub32(const bf16 *src, uint8_t *qs_dst, uint8_t *ds_dst,
                               int src_stride_bytes, int rows, int qs_row_bytes, int ds_row_bytes);

inline __attribute__((always_inline)) void dequant_w_chunk(bf16 *restrict W, const uint8 *restrict qw,
                                                           uint8 *restrict scale, const bf16 *restrict pick) {
  bf16 *a_s = (bf16 *)scale;
  float *c_s = (float *)(scale + Q4_GROUPS * N_TILE * 2);
  dq_scales(qw, a_s + 256, c_s, pick, (uint8 *)W);
  dq_words(W, qw + CHUNK_QS_OFF, a_s, c_s);
}

// Quantize dequantized bf16 W[8][64][32] in-place into W_i8[4][64][64] (bytes 0..16384)
// and float dw[INT8_NG][64] in `dw_out` (at start of 3072 B `scale`; `dw_out + 256` is 256 B inv_tmp).
inline __attribute__((always_inline)) void quant_w_bf16_to_int8(bf16 *__restrict W_bf, float *__restrict dw_out) {
  constexpr int M_SUB = INT8_GRP / 32;
  q8_quant_w(W_bf, dw_out, dw_out + 256, INT8_NG, M_SUB);
}

// Dequant Q4_K -> interleaved W_STAGE in `W` ([g][float dw[64] (256 B) | STEPS x int8[64][64]]).
// Used by L1-fed dqmm_q8; dqmm_q8s calls dequant_w_chunk + quant_w_bf16_to_int8 and streams directly.
__attribute__((noinline)) void dequant_w_stage_l1(uint8_t *__restrict W, const uint8 *__restrict qw,
                                                  uint8 *__restrict scale, const bf16 *__restrict pick) {
  constexpr int GRP_I8_V64 = INT8_STEPS * 64;     // 64 B vectors of W_i8 per group
  constexpr int GRP_STAGE_V64 = 4 + GRP_I8_V64;   // 256 B dw + W_i8 per group
  dequant_w_chunk((bf16 *)W, qw, scale, pick);
  float *dw_tmp = (float *)scale;
  quant_w_bf16_to_int8((bf16 *)W, dw_tmp);
  v16int32 *wv = (v16int32 *)W;
  const v16int32 *dv = (const v16int32 *)dw_tmp;
  // Pack backwards from g = INT8_NG-1 down to 0 (dst strictly right of src -> zero overlap).
#pragma clang loop unroll(disable)
  for (int g = INT8_NG - 1; g >= 0; --g) {
    const int src_i8 = g * GRP_I8_V64;
    const int dst_dw = g * GRP_STAGE_V64;
    const int dst_i8 = dst_dw + 4;
    for (int i = GRP_I8_V64 - 1; i >= 0; --i) chess_prepare_for_pipelining chess_loop_range(GRP_I8_V64, GRP_I8_V64)
      wv[dst_i8 + i] = wv[src_i8 + i];
    for (int i = 0; i < 4; ++i)
      wv[dst_dw + i] = dv[g * 4 + i];
  }
}

// Rescale native Q8_1 [rows][288 B] into X_PACK:
//   KB_MAJOR == false (in-place dst == src, dqmm_q8):
//     [0..rows*256): row-major int8[rows][256]; [dx_out_off..): float dx[INT8_NG][dx_stride_floats]
//   KB_MAJOR == true  (out-of-place src -> dst, dqmm_q8s):
//     [0..rows*256): kb-major int8[4][rows][64]; float dx[INT8_NG][rows] written to dx_out (or dst+rows*256 if null)
template <bool KB_MAJOR>
__attribute__((noinline)) void rescale_q8_to_xpack(const uint8_t *__restrict src, uint8_t *__restrict dst,
                                                   float *__restrict dx_buf, int rows, int dx_stride = 0) {
  constexpr int M_SUB = INT8_GRP / 32;
  const int stride = dx_stride ? dx_stride : rows;
  float *dx_wr = (KB_MAJOR && !dx_buf) ? (float *)(dst + rows * 256) : dx_buf;
  // Single pass over rows (16 B stack); r*256 <= r*288 makes !KB_MAJOR (dst==src) in-place safe.
  for (int r = 0; r < rows; ++r) {
    const uint8_t *rp = src + r * Q8_GRP_BYTES;
    const bf16 *dp = (const bf16 *)(rp + 256);
    float df[8];
#pragma clang loop unroll(full)
    for (int b = 0; b < 8; ++b) df[b] = (float)dp[b];
    int16_t ratio[8];
    for (int g = 0; g < INT8_NG; ++g) {
      const int b0 = g * M_SUB;
      float D = df[b0];
      for (int sb = 1; sb < M_SUB; ++sb)
        if (df[b0 + sb] > D) D = df[b0 + sb];
      dx_wr[g * stride + r] = D;
      float rc = (D > 0.0f) ? aie::inv(D) : 0.0f;
      float scale_q14 = rc * (2.0f - D * rc) * 16384.0f;
      for (int sb = 0; sb < M_SUB; ++sb) {
        const int b = b0 + sb;
        float biased = df[b] * scale_q14 + 12582912.0f;
        int ri = __builtin_bit_cast(int32_t, biased) - 0x4B400000;
        if (ri > 16384) ri = 16384;
        ratio[b] = (int16_t)ri;
      }
    }
    const int8 *sp = (const int8 *)rp;
#pragma clang loop unroll(full)
    for (int b = 0; b < 8; ++b) {
      aie::vector<int8, 32> q = aie::load_v<32>(sp + b * 32);
      aie::vector<int8, 32> qn = aie::mul(q, ratio[b]).to_vector<int8>(14);
      int8 *op = KB_MAJOR ? ((int8 *)dst + (b >> 1) * (rows * 64) + r * 64 + (b & 1) * 32)
                          : ((int8 *)dst + r * 256 + b * 32);
      aie::store_v(op, qn);
    }
  }
  if (!KB_MAJOR) {
    for (int g = 0; g < INT8_NG; ++g)
      for (int r = rows; r < stride; ++r) dx_wr[g * stride + r] = 0.0f;
    float *dx_dst = (float *)(dst + stride * 256);
    const int n_floats = INT8_NG * stride;
    for (int i = 0; i < n_floats; ++i) chess_prepare_for_pipelining
      dx_dst[i] = dx_wr[i];
  }
}

// Quantize one 32-col bf16 sub-block of `rows` rows (stride `src_stride` bf16) into:
//   qs_dst + r * qs_row_bytes + qs_off   (32 B aligned!)
//   ds_dst + r * ds_row_bytes + 2 * sub_b (d[sub_b]) and + 16 + 2 * sub_b (s[sub_b])
inline __attribute__((always_inline)) void quant_sub32_rows(const bf16 *__restrict src, int src_stride, int rows,
                                                            uint8_t *__restrict qs_dst, int qs_row_bytes, int qs_off,
                                                            uint8_t *__restrict ds_dst, int ds_row_bytes, int sub_b) {
  q8_quant_sub32(src, qs_dst + qs_off, ds_dst + 2 * sub_b, src_stride * 2, rows, qs_row_bytes, ds_row_bytes);
}

// Stream `rows` contiguous 288 B Q8_1 groups (9 x 256-bit words per row) from `stage` out on MS0.
__attribute__((noinline)) void put_q8_rows_ms(const uint8_t *__restrict stage, int rows, int tlast) {
  const v8int32 *p = (const v8int32 *)stage;
  const int total = rows * 9;
  for (int i = 0; i < total - 1; ++i) chess_prepare_for_pipelining chess_loop_range(143, 575)
    put_ms(p[i], 0);
  put_ms(p[total - 1], tlast);
}
