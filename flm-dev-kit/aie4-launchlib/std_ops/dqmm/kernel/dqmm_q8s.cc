//===- dqmm_q8s.cc - dqmm_q8_1 / dqmm_q8s: Phase-1 W stream + Phase-2 wstream + MS0 out -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call of dqmm_q8s_panel computes one word-aligned output unit across `lb` 64-row blocks:
//   - ybf == 1, glu == 0: 1 W panel  (64 cols)  -> lb x (64 x 64 bf16 = 2048 words) on MS0
//   - ybf == 1, glu == 1: 1 W panel  (64 cols)  -> lb x (64 x 32 bf16 = 1024 words) on MS0
//   - ybf == 0, glu == 0: 4 W panels (256 cols) -> lb x (64 x 256 Q8_1 = 4608 words) on MS0
//   - ybf == 0, glu == 1: 8 W panels (512 cols) -> lb x (64 x 256 Q8_1 = 4608 words) on MS0
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "dqmm_q8s_params.hpp"

typedef bfloat16 bf16;
using namespace dqmm_q8s;

// flags: bit 0 = zero acc_fp32 (first chunk), bit 1 = convert acc_fp32 -> dst_bf16 (last chunk)
extern "C" void q8_leafs(bf16 *dst_bf16, float *acc_fp32, const int8_t *x_q, const float *dx, float *dw_tmp,
                         int ng, int steps, int flags);

namespace {

#include "dqmm_q8_cvt.hpp"

constexpr int TILE_BF16 = L_BLOCK * N_TILE;       // 4096 bf16 = 8192 B
constexpr int HALF_BF16 = L_BLOCK * (N_TILE / 2); // 2048 bf16 = 4096 B

// Phase 0: Rescale `total_x` raw Q8_1 chunks from x0/x1 into kb-major X_PACK in o_bf and loop back via MS0.
__attribute__((noinline, minsize)) void run_phase0(uint8_t *restrict o_u8, int32_t *const xs[2], int &px,
                                                   int total_x, int x_prod, int x_cons) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < total_x; ++i) {
    uint8_t *xcur = (uint8_t *)xs[px];
    px ^= 1;
    acquire_greater_equal(xcur, x_cons, 1);
    rescale_q8_to_xpack<true>(xcur, o_u8, nullptr, L_BLOCK);
    release(xcur, x_prod, 1);
    put_n64_ms(o_u8, QX_WORDS / 16, 0);
  }
}

// Phase 1: Convert `fill` Q4_K chunks -> INT8 W_STAGE ([g][dw[64] | STEPS x W_i8]) and stream on MS0 -> MT_S2MM_WY0 + r.
__attribute__((noinline, minsize)) void emit_w_sub(bf16 *restrict o_bf, int32_t *const qs[2], int &pq,
                                                   uint8 *restrict scale, const bf16 *restrict pick, int fill,
                                                   int q_prod, int q_cons) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < fill; ++i) {
    uint8 *q = (uint8 *)qs[pq];
    pq ^= 1;
    acquire_greater_equal(q, q_cons, 1);
    dequant_w_chunk(o_bf, q, scale, pick);
    release(q, q_prod, 1);
    float *dw = (float *)scale;
    quant_w_bf16_to_int8(o_bf, dw);
    const uint8_t *wi8 = (const uint8_t *)o_bf;
#pragma clang loop unroll(disable)
    for (int g = 0; g < INT8_NG; ++g) {
      const v8int32 *dv = (const v8int32 *)(dw + g * N_TILE);
#pragma clang loop unroll(disable)
      for (int k = 0; k < 8; ++k) put_ms(dv[k], 0);
      put_n64_ms(wi8 + g * (INT8_STEPS * 4096), INT8_STEPS * 64, 0);
    }
  }
}

// Phase 2: Stream `kc_sub` W_STAGE chunks from SS0 against `kc_sub` X chunks from x0/x1.
__attribute__((noinline, minsize)) void run_wstream_block(bf16 *dst_bf16, float *acc_fp32, int32_t *const xs[2],
                                                          int &px, uint8_t *x_tmp, float *scale_f, int kc_sub,
                                                          bool first_sub, bool last_sub, bool phase0_done,
                                                          int x_prod, int x_cons) {
#pragma clang loop unroll(disable)
  for (int kc = 0; kc < kc_sub; ++kc) {
    uint8_t *xcur = (uint8_t *)xs[px];
    px ^= 1;
    acquire_greater_equal(xcur, x_cons, 1);
    const int8_t *x_q;
    const float *dx;
    if (phase0_done) {
      x_q = (const int8_t *)xcur;
      dx = (const float *)(xcur + 16384);
    } else {
      float *dx_tmp = scale_f + N_TILE; // scale_f[0..63] reserved for dw_tmp
      rescale_q8_to_xpack<true>(xcur, x_tmp, dx_tmp, L_BLOCK);
      x_q = (const int8_t *)x_tmp;
      dx = dx_tmp;
    }
    const int leaf_flags = ((first_sub && kc == 0) ? 1 : 0) | ((last_sub && kc == kc_sub - 1) ? 2 : 0);
    q8_leafs(dst_bf16, acc_fp32, x_q, dx, scale_f, INT8_NG, INT8_STEPS, leaf_flags);
    release(xcur, x_prod, 1);
  }
}

__attribute__((noinline, minsize)) void quant_pair64(const bf16 *gu_tmp, uint8_t *qs, int qs_stride, int qs_off,
                                                     uint8_t *ds, int ds_stride, int sub_b0) {
  quant_sub32_rows(gu_tmp, 64, L_BLOCK, qs, qs_stride, qs_off, ds, ds_stride, sub_b0);
  quant_sub32_rows(gu_tmp + 32, 64, L_BLOCK, qs, qs_stride, qs_off + 32, ds, ds_stride, sub_b0 + 1);
}

__attribute__((noinline, minsize)) void put_q8_split_ms(const v8int32 *head, int head_n, const v8int32 *tail, int tail_n,
                                                        const v8int32 *ds, int tlast) {
#pragma clang loop unroll(disable)
  for (int r = 0; r < L_BLOCK; ++r) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < head_n; ++i) put_ms(head[r * head_n + i], 0);
#pragma clang loop unroll(disable)
    for (int i = 0; i < tail_n; ++i) put_ms(tail[r * tail_n + i], 0);
    put_ms(ds[r], (r == L_BLOCK - 1) ? tlast : 0);
  }
}

__attribute__((noinline)) void trace_sync0() { event0(); }
__attribute__((noinline)) void trace_sync1() { event1(); }

} // namespace

extern "C" __attribute__((noinline, minsize)) void zero_int32(int32_t *p, int32_t n) {
#pragma clang loop unroll(disable)
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" __attribute__((noinline, minsize)) void make_pick(bf16 *pick) {
  zero_int32((int32_t *)pick, PICK_LANES * PICK_LANES / 2);
#pragma clang loop unroll(disable)
  for (int t = 0; t < PICK_LANES; t++)
    pick[PICK_LANES * t + 16 * (t >> 4) + 8 * (t & 1) + 2 * ((t >> 2) & 3) + ((t >> 1) & 1)] = bf16(PICK_SCALE);
}

extern "C" __attribute__((minsize)) void dqmm_q8s_panel(int32_t *rtp, int32_t *q0, int32_t *q1, int32_t *x0, int32_t *x1,
                                                        int32_t *o_i, int32_t *stage_i, int32_t *scale_i, int32_t *pick_i,
                                                        int32_t *pp, int32_t q_prod, int32_t q_cons, int32_t x_prod,
                                                        int32_t x_cons, int32_t go) {
  static int left, fill, lb, glu, kc_sub, k_subs, ybf, gunits, u_in_grp;
  while (left == 0) {
    acquire_greater_equal(rtp, go, 1);
    const int32_t word = ((volatile int32_t *)rtp)[RTP_IDX_PARAMS];
    const int32_t units = ((volatile int32_t *)rtp)[RTP_IDX_UNITS];
    gunits = ((volatile int32_t *)rtp)[RTP_IDX_GUNITS];
    fill = word & ((1 << RTP_FILL_BITS) - 1);
    lb = (word >> RTP_LB_SHIFT) & 15;
    glu = (word >> RTP_GLU_SHIFT) & 1;
    kc_sub = (word >> RTP_KC_SHIFT) & 31;
    k_subs = (word >> RTP_KSUBS_SHIFT) & 15;
    ybf = (word >> RTP_YBF_SHIFT) & 1;
    left = units;
    u_in_grp = 0;
  }
  left--;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();

  int32_t *const qs[2] = {q0, q1};
  int32_t *const xs[2] = {x0, x1};
  int pq = pp[PP_IDX_Q], px = pp[PP_IDX_X];
  bf16 *const o_bf = (bf16 *)o_i;            // 32768 B
  uint8_t *const st_u8 = (uint8_t *)stage_i; // 34816 B: persistent across sub_panels and k_subs
  uint8 *const scale = (uint8 *)scale_i;
  const bf16 *const pick = (const bf16 *)pick_i;
  const int sub_panels = ybf ? 1 : (glu ? 8 : 4);
  const bool phase0_en = (gunits > 0);

  if (phase0_en && u_in_grp == 0) {
    run_phase0((uint8_t *)o_bf, xs, px, lb * kc_sub * k_subs, x_prod, x_cons);
  }
  if (phase0_en && ++u_in_grp == gunits) u_in_grp = 0;

#pragma clang loop unroll(disable)
  for (int sp = 0; sp < sub_panels; ++sp) {
#pragma clang loop unroll(disable)
    for (int sub = 0; sub < k_subs; ++sub) {
      emit_w_sub(o_bf, qs, pq, scale, pick, fill, q_prod, q_cons);
      const bool first = (sub == 0), last = (sub + 1 == k_subs);
#pragma clang loop unroll(disable)
      for (int s = 0; s < lb; ++s) {
        if (ybf) {
          float *acc_s = (k_subs == 1) ? (float *)o_bf : ((float *)st_u8 + s * ACC_ELEMS);
          bf16 *gu_dst = (k_subs == 1) ? ((bf16 *)st_u8 + s * TILE_BF16) : (o_bf + s * TILE_BF16);
          run_wstream_block(gu_dst, acc_s, xs, px, (uint8_t *)o_bf + 16384, (float *)scale, kc_sub, first, last,
                            phase0_en, x_prod, x_cons);
        } else {
          const bool lb1 = (lb == 1);
          float *acc_s = lb1 ? (float *)(st_u8 + 18432) : (float *)o_bf;
          bf16 *gu_tmp = lb1 ? o_bf : (bf16 *)((uint8_t *)o_bf + 24576);
          run_wstream_block(gu_tmp, acc_s, xs, px, (uint8_t *)o_bf + 16384, (float *)scale, kc_sub, first, last,
                            phase0_en, x_prod, x_cons);
          if (last) {
            uint8_t *ds_s = lb1 ? (st_u8 + 256) : (st_u8 + 28672 + s * (L_BLOCK * 32));
            const int ds_st = lb1 ? Q8_GRP_BYTES : 32;
            if (!glu) {
              const bool tail = !lb1 && (sp == 3);
              uint8_t *qs_s = lb1 ? st_u8 : (tail ? ((uint8_t *)o_bf + 16384 + s * (L_BLOCK * 64)) : (st_u8 + s * (L_BLOCK * 192)));
              quant_pair64(gu_tmp, qs_s, lb1 ? Q8_GRP_BYTES : (tail ? 64 : 192), tail ? 0 : sp * 64, ds_s, ds_st, 2 * sp);
            } else {
              bf16 *h_tmp = lb1 ? (o_bf + TILE_BF16) : o_bf;
              mx_glus_bf16(gu_tmp, GLU_TBL.v, h_tmp, L_BLOCK);
              const bool tail = !lb1 && (sp == 7);
              uint8_t *qs_s = lb1 ? st_u8 : (tail ? ((uint8_t *)o_bf + 16384 + s * (L_BLOCK * 32)) : (st_u8 + s * (L_BLOCK * 224)));
              quant_sub32_rows(h_tmp, 32, L_BLOCK, qs_s, lb1 ? Q8_GRP_BYTES : (tail ? 32 : 224), tail ? 0 : sp * 32, ds_s, ds_st, sp);
            }
          }
        }
      }
    }
  }

  pp[PP_IDX_Q] = pq;
  pp[PP_IDX_X] = px;

  // Stream output blocks on MS0:
#pragma clang loop unroll(disable)
  for (int s = 0; s < lb; ++s) {
    const int tlast = (left == 0 && s == lb - 1);
    if (ybf) {
      const bf16 *base = (k_subs == 1) ? (const bf16 *)st_u8 : o_bf;
      put_n64_ms(base + s * TILE_BF16, L_BLOCK * 2, tlast);
    } else if (lb == 1) {
      put_q8_rows_ms(st_u8, L_BLOCK, tlast);
    } else {
      const int hn = glu ? 7 : 6, tn = glu ? 1 : 2;
      const v8int32 *head = (const v8int32 *)(st_u8 + s * (L_BLOCK * hn * 32));
      const v8int32 *tail = (const v8int32 *)((const uint8_t *)o_bf + 16384 + s * (L_BLOCK * tn * 32));
      const v8int32 *ds = (const v8int32 *)(st_u8 + 28672 + s * (L_BLOCK * 32));
      put_q8_split_ms(head, hn, tail, tn, ds, tlast);
    }
  }
  trace_sync1();
}
