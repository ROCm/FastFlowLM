// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "wht_int.h"

extern "C" {
void dense_hblk(float *__restrict e, uint8_t *__restrict tab, int32_t K, int32_t b) {
  xh_int_wht<float>(e, tab, (unsigned)K, 8u * (unsigned)b);
}
}
