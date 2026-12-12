// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemm.h"

extern "C" {
void gemm(float *acc, uint8 *x0, uint8 *x1, uint8 *w0, uint8 *w1, uint8 *scratch, int *rtp, float *f1, float *f2) {
    gemm_body(acc, x0, x1, w0, w1, scratch, rtp, f1, f2);
}
}
