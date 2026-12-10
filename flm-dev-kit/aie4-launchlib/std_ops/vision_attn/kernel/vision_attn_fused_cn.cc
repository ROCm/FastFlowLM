//===- vision_attn_fused_cn.cc - attention cores 1..3 of vision_attn_fused -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "vision_attn_fused_common.hpp"

extern "C" void vision_attn_fused_cn_init(int32_t *__restrict pp) {
  for (int i = 0; i < vision_attn_fused::PP_LEN; i++)
    pp[i] = 0;
}

extern "C" void vision_attn_fused_cn(int32_t *__restrict q_in, int32_t *__restrict hdr,
                                     int32_t *__restrict b1, int32_t *__restrict pp, int32_t r) {
  vf::run_attn_head(q_in, hdr, b1, pp, r);
}
