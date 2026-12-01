// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "dequant_mm_acc16.h"

extern "C" {
#if ACC16_WBFP
// vision build: even core of a row pair (rows 2, 4): k half 0 of the pre-packed bf16 weights
void dequant_mm_e(bf16 *y_acc, uint8 *x_ping, uint8 *x_pong, bf16 *btab, uint8 *w_e, uint8 *w_o,
                  int *K_div_k, int *rtp_act) {
    mm_acc16_w16<true>(y_acc, x_ping, x_pong, btab, w_e, w_o, K_div_k, rtp_act);
}
#else
// even core of a row pair (rows 2, 4): k half 0 of every block, own qw buffer = blocks 0 / 2
void dequant_mm_e(bf16 *y_acc, uint8 *x_ping, uint8 *x_pong, uint8 *qw_e, uint8 *qw_o,
                  uint8 *w_e, uint8 *w_o, int *K_div_k, int *rtp_act,
                  bf16 *tab_a, bf16 *tab_b) {
    dequant_mm_acc16<true>(y_acc, x_ping, x_pong, qw_e, qw_o, w_e, w_o, K_div_k, rtp_act, tab_a, tab_b);
}
#endif
}
