// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "dequant_mm_bfp16.h"

extern "C" {

    // the even core of a row pair (rows 2, 4); see dequant_mm_body
    void dequant_mm_e(
        bf16 * y_ping,
        bf16 * y_pong,
        bf16 * x_ping,
        bf16 * x_pong,
        uint8 * qw_ping,
        uint8 * qw_pong,
        uint8 * w_s0,
        uint8 * w_s1,
        uint8 * xc,
        float * y_acc,
        int * K_div_k,
        int * rtp_activate
    ) {
        dequant_mm_body<true>(y_ping, y_pong, x_ping, x_pong, qw_ping, qw_pong, w_s0, w_s1, xc, y_acc,
                              K_div_k, rtp_activate);
    }
}
