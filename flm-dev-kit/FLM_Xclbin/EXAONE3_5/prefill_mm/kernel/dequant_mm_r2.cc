// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// SHARE build, core row 4 (dequant_mm_share.h); empty in the other builds
#if ACC16_SHARE
#include "dequant_mm_share.h"

extern "C" {
void dequant_mm_r2(bf16 *y_acc0, bf16 *y_acc1, uint8 *x0, uint8 *x1, uint8 *xp0, uint8 *xp1, uint8 *qw, uint8 *qwp, uint8 *w,
                   uint8 *d0, uint8 *d1, int *K_div_k, int *rtp_act, bf16 *tab_a, bf16 *tab_b) {
    dequant_mm_share<2>(y_acc0, y_acc1, x0, x1, xp0, xp1, qw, qwp, w, d0, d1, K_div_k, rtp_act, tab_a, tab_b);
}
}
#endif
