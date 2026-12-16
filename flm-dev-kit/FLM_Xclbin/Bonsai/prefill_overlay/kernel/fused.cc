// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Bonsai-8B prefill overlay core program: the prefill matmul (../prefill_mm) + the prefill attention
// (../prefill_attn), both unchanged, + a dispatcher. Built twice: OVL_EVEN=1 for core rows 2 and 4 (fused_e),
// OVL_EVEN=0 for rows 3 and 5 (fused_o). See ../README.md.
#include <stdint.h>
#include <math.h>
#include <type_traits>
#include <aie_api/aie.hpp>
#include "overlay_layout.h"

namespace pmm {
#if OVL_EVEN
#include "../../prefill_mm/kernel/dequant_mm_e.cc"
#else
#include "../../prefill_mm/kernel/dequant_mm_o.cc"
#endif
}

namespace pat {
#include "../../prefill_attn/kernel/attn.cc"
}

#if OVL_EVEN
#define FUSED fused_e
#define MM_KERNEL pmm::dequant_mm_e
#else
#define FUSED fused_o
#define MM_KERNEL pmm::dequant_mm_o
#endif

#if Q1_SPLIT
#define MM_W_PARAMS uint8_t *w_e3, uint8_t *w_e1, uint8_t *w_o3, uint8_t *w_o1, float *y_acc
#define MM_W_ARGS w_e3, w_e1, w_o3, w_o1, y_acc
#else
#define MM_W_PARAMS uint8_t *w_s0, uint8_t *w_s1, float *y_acc, float *t_buf
#define MM_W_ARGS w_s0, w_s1, y_acc, t_buf
#endif

template <typename T>
static inline T *at(uint8_t *x0, int address) {
    return reinterpret_cast<T *>(x0 + (address - CT_MM_X_0));
}

static inline void run_attn(uint8_t *x0, int32_t row, int32_t col_parity) {
    pat::attn(at<bfloat16>(x0, CT_AT_O_0), at<bfloat16>(x0, CT_AT_O_1), at<bfloat16>(x0, CT_AT_Q),
              at<bfloat16>(x0, CT_AT_IN_0), at<bfloat16>(x0, CT_AT_IN_1),
              at<bfloat16>(x0, CT_AT_S), at<bfloat16>(x0, CT_AT_M), at<float>(x0, CT_AT_Y),
              at<int>(x0, CT_AT_L_BEGIN_ATTN_CORE), at<int>(x0, CT_AT_L_CHUNKS_ATTN_CORE),
              at<int>(x0, CT_AT_WINDOW_SIZE_ATTN_CORE), row, col_parity);
}

extern "C" {
void FUSED(bfloat16 *y_ping, bfloat16 *y_pong, uint8_t *x_ping, uint8_t *x_pong, uint8_t *qw_ping, uint8_t *qw_pong,
           MM_W_PARAMS, int *K_div_k, int *rtp_act, int32_t *words, int32_t row, int32_t col_parity) {
    acquire_greater_equal(OP_LOCK + 48, 1);
    const int op = ((volatile int32_t *)words)[0];
    const int calls = ((volatile int32_t *)words)[1];
    if (op == OP_MM) {
        for (int c = 0; c < calls; c++) {
            MM_KERNEL(y_ping, y_pong, x_ping, x_pong, qw_ping, qw_pong, MM_W_ARGS, K_div_k, rtp_act);
        }
    } else if (op == OP_ATTN) {
        for (int c = 0; c < calls; c++) {
            run_attn(x_ping, row, col_parity);
        }
    }
}
}
