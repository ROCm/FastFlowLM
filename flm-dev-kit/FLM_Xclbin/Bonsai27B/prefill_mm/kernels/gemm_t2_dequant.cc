// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemm_t2_dequant.h"

extern "C" {
void gqd_entry_k0(const uint8_t *__restrict band, uint8_t *__restrict scratch) {
  gqd_t2_ky_int(band, 0u, reinterpret_cast<int8_t *>(scratch));
}
void gqd_entry_k1(const uint8_t *__restrict band, uint8_t *__restrict scratch) {
  gqd_t2_ky_int(band, 1u, reinterpret_cast<int8_t *>(scratch));
}
}
