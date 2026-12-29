// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#define GEMV_PER_CALL 1
#define GEMV_T2_CHUNK 2176
#include "gemv_t2.h"

extern "C" {
void gemv_t2_gms(const uint8_t *__restrict t, const uint8_t *__restrict tab, float *__restrict ms,
                 int32_t group, int32_t per_band, int32_t which) {
  gemv_t2_chunk_rt(t, tab, (unsigned)group, (unsigned)per_band, ms + (which ? 64 : 0), 2);
}
}
