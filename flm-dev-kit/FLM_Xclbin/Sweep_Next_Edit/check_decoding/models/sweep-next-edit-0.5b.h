// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file sweep-next-edit-0.5b.h
///@brief Model parameters for Sweep Next-Edit 0.5B (Qwen2.5-Coder fine-tune), as packed by FLM_Q4NX_Converter -f sweep-next-edit
#ifndef __SWEEP_NEXT_EDIT_0_5B_H__
#define __SWEEP_NEXT_EDIT_0_5B_H__

#if MODEL_TYPE == SWEEP_NEXT_EDIT_0_5B
constexpr int   MODEL_DIM         = 1024;   // 896 zero-padded by the converter
constexpr int   NUM_ATTN_HEADS    = 16;     // 14 + two zero heads (slots 7 and 15)
constexpr int   NUM_KV_HEADS      = 4;      // 2 in the checkpoint, each repeated once by the converter
constexpr int   INTERMEDIATE_SIZE = 5120;   // 4864 zero-padded by the converter
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 64;
constexpr int   VOCAB_SIZE        = 151936;
constexpr float ATTN_SCALE        = 0.125f;  // DH^-0.5
constexpr float RMS_NORM_EPS      = 8.75e-7f;  // 1e-6 * 896 / 1024: the mean runs over the padded 1024

#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QKV_BIAS
#define ATTN_QK_NATIVE_BF16   // attn_qk.cc: Q.K on the native bf16 mmul with fp32 scores (layer 0 has outlier q/k lanes)

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
#define QUANT_TYPE __Q8_0__
constexpr int   PARALLEL_ROWS       = 32;
#endif

#endif // __SWEEP_NEXT_EDIT_0_5B_H__
