// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// MiniCPM-V-4.7 q80 prefill overlay core program: bfp16 matmul (../bfp16_mm, MODEL_TYPE=OVL) + prefill attention
// (../gated_attention_prefill_chunked) + dispatcher. Built twice: OVL_EVEN=1 for core rows 2 and 4 (gemm_e),
// OVL_EVEN=0 for rows 3 and 5 (gemm_o). See ../README.md.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <type_traits>
#include <aie_api/aie.hpp>
#include "overlay_layout.h"

namespace gmm {
#if OVL_EVEN
#include "../../bfp16_mm/kernel/gemm_e.cc"
#else
#include "../../bfp16_mm/kernel/gemm_o.cc"
#endif
}

namespace pat {
#include "../../gated_attention_prefill_chunked/kernel/attn.cc"
}

template <typename T>
static inline T* at(int8_t* arena, int address) {
    return reinterpret_cast<T*>(arena + (address - CT_ARENA_BASE));
}

static inline void run_mm(int8_t* arena, int8_t* pair_arena) {
    uint8* x0 = at<uint8>(arena, CT_MM_X0);
    uint8* x1 = at<uint8>(arena, CT_MM_X1);
    float* acc = at<float>(arena, CT_MM_ACC);
    int* rtp = at<int>(arena, CT_MM_RTP);
#if OVL_EVEN
    uint8* w_lo0 = at<uint8>(arena, CT_MM_W0);
    uint8* w_lo1 = at<uint8>(arena, CT_MM_W1);
    uint8* w_hi0 = at<uint8>(pair_arena, CT_MM_W0);
    uint8* w_hi1 = at<uint8>(pair_arena, CT_MM_W1);
    gmm::gemm_e(acc, x0, x1, w_lo0, w_lo1, w_hi0, w_hi1, rtp);
#else
    uint8* w_lo0 = at<uint8>(pair_arena, CT_MM_W0);
    uint8* w_lo1 = at<uint8>(pair_arena, CT_MM_W1);
    uint8* w_hi0 = at<uint8>(arena, CT_MM_W0);
    uint8* w_hi1 = at<uint8>(arena, CT_MM_W1);
    gmm::gemm_o(acc, x0, x1, w_lo0, w_lo1, w_hi0, w_hi1, rtp);
#endif
}

static inline void run_attn(int8_t* arena, int32_t row, int32_t col_parity) {
    pat::attn(at<bfloat16>(arena, CT_AT_O_0), at<bfloat16>(arena, CT_AT_O_1),
              at<bfloat16>(arena, CT_AT_Q),
              at<bfloat16>(arena, CT_AT_IN_0), at<bfloat16>(arena, CT_AT_IN_1),
              at<bfloat16>(arena, CT_AT_S), at<bfloat16>(arena, CT_AT_M), at<float>(arena, CT_AT_Y),
              at<int>(arena, CT_AT_L_BEGIN_ATTN_CORE), at<int>(arena, CT_AT_L_CHUNKS_ATTN_CORE),
              at<int>(arena, CT_AT_WINDOW_SIZE_ATTN_CORE), row, col_parity);
}

// Upstream mlir-aie names the object on the external_func, and a symbol is
// declared once, so the even and odd builds export different names.
#if OVL_EVEN
#define FUSED_SYMBOL fused_e
#else
#define FUSED_SYMBOL fused_o
#endif

extern "C" {
void FUSED_SYMBOL(int8_t* arena, int8_t* pair_arena, int32_t row, int32_t col_parity) {
    volatile int32_t* words = at<volatile int32_t>(arena, CT_DISPATCH);
    acquire_greater_equal(OP_LOCK + 48, 1);
    const int op = words[0];
    const int calls = words[1];

    if (op == OP_MM) {
        if (words[2] != 0) {
            gmm::w_pong = false;
            words[2] = 0;
        }
        for (int c = 0; c < calls; c++) {
            run_mm(arena, pair_arena);
        }
    } else if (op == OP_ATTN) {
        for (int c = 0; c < calls; c++) {
            run_attn(arena, row, col_parity);
        }
    }
}
}
