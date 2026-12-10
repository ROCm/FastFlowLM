// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// MiniCPM-V-4.7 q80 vision overlay core program: vision mm (design P) + vision attention (kv_once; op OP_ATTN48 is
// the same kernel with 48 query rows per core) + dispatcher.
// See ../README.md.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <type_traits>
#include <aie_api/aie.hpp>
#include "overlay_layout.h"

namespace vmm {
#include "../../vision_mm_p2/kernel/mm.cc"
}

namespace vat {
#include "../../vision_attn_kv/kernel/attn.cc"
}

template <typename T>
static inline T* at(int8_t* arena, int address) {
    return reinterpret_cast<T*>(arena + (address - CT_ARENA_BASE));
}

extern "C" {
void fused(int8_t* arena, int32_t col_parity) {
    volatile int32_t* words = at<volatile int32_t>(arena, CT_DISPATCH);
    acquire_greater_equal(OP_LOCK + 48, 1);
    const int op = words[0];
    const int calls = words[1];

    if (op == OP_MM) {
        // a switch to the matmul restarted the core's w chain at its first buffer: so does the kernel's w selector
        if (words[2] != 0) {
            vmm::mm_reset_w();
            words[2] = 0;
        }
        for (int c = 0; c < calls; c++) {
            vmm::mm(at<const uint8_t>(arena, CT_MM_X_0), at<const uint8_t>(arena, CT_MM_X_1),
                    at<const uint8_t>(arena, CT_MM_W_0), at<const uint8_t>(arena, CT_MM_W_1),
                    at<bfloat16>(arena, CT_MM_Y_0), at<bfloat16>(arena, CT_MM_Y_1),
                    at<float>(arena, CT_MM_Y_ACC), at<float>(arena, CT_MM_B),
                    at<int>(arena, CT_MM_RTP));
        }
    } else if (op == OP_ATTN || op == OP_ATTN48) {
        const int lq_rt = op == OP_ATTN48 ? 48 : vat::lq;
        for (int c = 0; c < calls; c++) {
            vat::attn(at<bfloat16>(arena, CT_AT_O_0), at<bfloat16>(arena, CT_AT_O_1),
                      at<bfloat16>(arena, CT_AT_Q_0), at<bfloat16>(arena, CT_AT_Q_1),
                      at<bfloat16>(arena, CT_AT_Q),
                      at<bfloat16>(arena, CT_AT_IN_0), at<bfloat16>(arena, CT_AT_IN_1),
                      at<bfloat16>(arena, CT_AT_S), at<float>(arena, CT_AT_Y),
                      at<int>(arena, CT_AT_L_ATTN_CORE), col_parity, lq_rt);
        }
    }
}
}
