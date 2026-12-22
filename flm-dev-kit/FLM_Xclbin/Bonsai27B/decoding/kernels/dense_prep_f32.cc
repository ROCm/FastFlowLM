// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "wht_int.h"

extern "C" {
void dense_prep_f32(bfloat16 *__restrict e, uint8_t *__restrict tab, int32_t K, int32_t i) {
  if (K == 0) {
    const uint8_t *__restrict src = (const uint8_t *)e;
    uint8_t *__restrict dst = tab + 4096u * (unsigned)i;
#pragma clang loop unroll(disable)
    for (unsigned k = 0; k < 4096; k += 64) aie::store_v(dst + k, aie::load_v<64>(src + k));
    return;
  }
  xh_int_wht<float>((float *)e, tab, (unsigned)K, 8u * (unsigned)i);
}
}
