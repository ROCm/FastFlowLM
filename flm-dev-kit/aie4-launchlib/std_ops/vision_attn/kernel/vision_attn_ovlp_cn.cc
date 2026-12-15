//===- vision_attn_ovlp_cn.cc - attention cores 0..2 of vision_attn_ovlp -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "vision_attn_ovlp_params.hpp"
#define VISION_ATTN_PARAMS_NS vision_attn_ovlp
#define VISION_ATTN_MAX_PASS 5
#define VISION_ATTN_O_OFF vision_attn_ovlp::B3_O_OFF
#include "vision_attn_fused_common.hpp"

extern "C" void vision_attn_ovlp_cn_init(int32_t *__restrict pp) {
  for (int i = 0; i < vision_attn_ovlp::PP_LEN; i++)
    pp[i] = 0;
}

extern "C" void vision_attn_ovlp_cn(int32_t *__restrict q_in, int32_t *__restrict hdr,
                                    int32_t *__restrict b1, int32_t *__restrict pp, int32_t r) {
  vf::run_attn_head(q_in, hdr, b1, pp, r);
}
