// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "wht.h"
#include "wht_int.h"
#include "xh_signs.h"

extern "C" {
void dense_prep(bfloat16 *__restrict e, uint8_t *__restrict tab, int32_t K, int32_t i) {
  const unsigned total = (unsigned)K / 128, g0 = 16u * (unsigned)i;
  const unsigned ng = (g0 + 16u <= total) ? 16u : total - g0;
  if ((unsigned)K == XH_OG_K)
    xh_signs_bf16(e, xh_og_bits + 64u * (unsigned)i, ng * 128u);
  xh_int_wht<bfloat16>(e, tab, (unsigned)K, g0);
  if (ng > 8u)
    xh_int_wht<bfloat16>(e + 1024, tab, (unsigned)K, g0 + 8u);
}
}
