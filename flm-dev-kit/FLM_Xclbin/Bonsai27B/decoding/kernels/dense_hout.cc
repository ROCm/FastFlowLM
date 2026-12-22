// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" {
void dense_hout(const uint8_t *__restrict tab, uint8_t *__restrict o, int32_t g) {
  const uint8_t *__restrict src = tab + 4096u * (unsigned)g;
#pragma clang loop unroll(disable)
  for (unsigned k = 0; k < 4096; k += 64) aie::store_v(o + k, aie::load_v<64>(src + k));
}
}
