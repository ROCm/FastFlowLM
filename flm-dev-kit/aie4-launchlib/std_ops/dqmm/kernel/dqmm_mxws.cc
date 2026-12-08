//===- dqmm_mxws.cc - dqmm design mxw / dqmm_mxws: Phase-1 W expand + stream, Phase-2 wstream + MS0 out -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The stream image of design mxw (dqmm_mxs.cc with packed MX33 W: the Q4_K convert is the piece expand).
// One call of dqmm_mxws_panel computes one word-aligned output unit across `lb` 64-row blocks:
//   - ybf == 1, glu == 0: 1 W panel  (64 cols)  -> lb x (64 x 64 bf16 = 2048 words) on MS0
//   - ybf == 1, glu == 1: 1 W panel  (64 cols)  -> lb x (64 x 32 bf16 = 1024 words) on MS0
//   - ybf == 0, glu == 0: 2 W panels (128 cols) -> lb x (64 x 128 MX33 = 2112 words) on MS0
//   - ybf == 0, glu == 1: 4 W panels (256 cols) -> lb x (64 x 128 MX33 = 2112 words) on MS0
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "dqmm_mxws_params.hpp"

typedef bfloat16 bf16;
using namespace dqmm_mxws;

// flags: bit 0 = zero_acc, bit 1 = load_acc, bit 2 = store_acc (fp32), bit 3 = store_bf16
extern "C" void mx_leafs(bf16 *dst_bf16, float *dst_acc, const int8_t *x0, const int8_t *x1, int chunks, int flags,
                         int x_prod, int x_cons);

namespace {

#include "dqmm_mxw.hpp"

constexpr int TILE_BF16 = L_BLOCK * N_TILE;     // 4096 bf16 = 8192 B
constexpr int HALF_BF16 = L_BLOCK * (N_TILE / 2); // 2048 bf16 = 4096 B

// Expand `fill` W chunks of one sub-panel and stream each 18432 B staging chunk on MS0 -> MT_S2MM_WY0 + r.
__attribute__((noinline, minsize)) void emit_w_sub(uint8 *restrict o, uint8 *const qs[2], int &pq, int fill, int q_prod,
                                                   int q_cons) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < fill; ++i) {
    expand_chunk(o, qs, pq, q_prod, q_cons);
    put_n64_ms(o, W_STAGE_BYTES / 64, 0);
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

extern "C" __attribute__((minsize)) void dqmm_mxws_panel(int32_t *rtp, uint8 *q0, uint8 *q1, int8_t *x0, int8_t *x1,
                                                         uint8 *o, float *acc, int32_t *pp,
                                                        int32_t q_prod, int32_t q_cons, int32_t x_prod, int32_t x_cons,
                                                        int32_t go) {
  static int left, fill, lb, glu, kc_sub, k_subs, ybf;
  while (left == 0) {
    acquire_greater_equal(rtp, go, 1);
    const int32_t word = ((volatile int32_t *)rtp)[RTP_IDX_PARAMS];
    const int32_t units = ((volatile int32_t *)rtp)[RTP_IDX_UNITS];
    fill = word & ((1 << RTP_FILL_BITS) - 1);
    lb = (word >> RTP_LB_SHIFT) & 15;
    glu = (word >> RTP_GLU_SHIFT) & 1;
    kc_sub = (word >> RTP_KC_SHIFT) & 31;
    k_subs = (word >> RTP_KSUBS_SHIFT) & 15;
    ybf = (word >> RTP_YBF_SHIFT) & 1;
    left = units;
  }
  left--;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  uint8 *const qs[2] = {q0, q1};
  int pq = pp[PP_IDX_Q];
  bf16 *acc_bf = (bf16 *)acc;
  bf16 *o_bf = (bf16 *)o;
  const int sub_panels = ybf ? 1 : (glu ? 4 : 2);
  bf16 *const h_base = (k_subs == 1) ? acc_bf : acc_bf + 2 * TILE_BF16;

#pragma clang loop unroll(disable)
  for (int sp = 0; sp < sub_panels; ++sp) {
#pragma clang loop unroll(disable)
    for (int sub = 0; sub < k_subs; ++sub) {
      emit_w_sub(o, qs, pq, fill, q_prod, q_cons);
      const bool first = (sub == 0), last = (sub + 1 == k_subs);
      const int flags = (first ? 1 : 2) | (last ? 8 : 4);
#pragma clang loop unroll(disable)
      for (int s = 0; s < lb; ++s) {
        if (!last) {
          mx_leafs(nullptr, acc + s * ACC_ELEMS, x0, x1, kc_sub, flags, x_prod, x_cons);
        } else if (glu) {
          bf16 *gu_tmp = (sp < 3) ? o_bf : o_bf + 2 * HALF_BF16;
          bf16 *h_dst = (sp < 3) ? h_base + (sp * lb + s) * HALF_BF16 : o_bf + s * HALF_BF16;
          mx_leafs(gu_tmp, acc + s * ACC_ELEMS, x0, x1, kc_sub, flags, x_prod, x_cons);
          mx_glus_bf16(gu_tmp, GLU_TBL.v, h_dst, L_BLOCK);
        } else if (ybf) {
          bf16 *dst = (k_subs == 1) ? (s < 6 ? acc_bf + s * TILE_BF16 : o_bf + (s - 6) * TILE_BF16)
                                    : (s < 2 ? o_bf + s * TILE_BF16 : acc_bf);
          mx_leafs(dst, acc + s * ACC_ELEMS, x0, x1, kc_sub, flags, x_prod, x_cons);
        } else {
          bf16 *dst = (sp == 0) ? ((k_subs == 1 ? acc_bf : acc_bf + 4 * TILE_BF16) + s * TILE_BF16)
                                : ((k_subs == 1 && s < 2) ? acc_bf + (4 + s) * TILE_BF16
                                                          : o_bf + (k_subs == 1 ? s - 2 : s) * TILE_BF16);
          mx_leafs(dst, acc + s * ACC_ELEMS, x0, x1, kc_sub, flags, x_prod, x_cons);
        }
      }
    }
  }

#pragma clang loop unroll(disable)
  for (int s = 0; s < lb; ++s) {
    const int tlast = (left == 0 && s == lb - 1);
    if (ybf) {
      if (!glu) {
        const bf16 *src = (k_subs == 1) ? (s < 6 ? acc_bf + s * TILE_BF16 : o_bf + (s - 6) * TILE_BF16)
                                        : (s < 2 ? o_bf + s * TILE_BF16 : acc_bf);
        put_n64_ms(src, L_BLOCK * 2, tlast);
      } else {
        put_n64_ms(h_base + s * HALF_BF16, L_BLOCK, tlast);
      }
    } else if (!glu) {
      const bf16 *p0_base = (k_subs == 1) ? acc_bf : acc_bf + 4 * TILE_BF16;
      const bf16 *p1_s = (k_subs == 1 && s < 2) ? acc_bf + (4 + s) * TILE_BF16
                                                : o_bf + (k_subs == 1 ? s - 2 : s) * TILE_BF16;
      mx_pair_bf16_ms(p0_base + s * TILE_BF16, p1_s, L_BLOCK, tlast);
    } else {
      mx_quad_bf16_ms(h_base + s * HALF_BF16, o_bf + s * HALF_BF16, lb * HALF_BF16 * 2, L_BLOCK, tlast);
    }
  }

  pp[PP_IDX_Q] = pq;
  trace_sync1();
}
