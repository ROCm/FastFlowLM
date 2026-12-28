// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file exaone-2.4b.h
///@brief Model parameters of EXAONE-3.5-2.4B-Instruct
#ifndef __EXAONE_2_4B_H__
#define __EXAONE_2_4B_H__

#if MODEL_TYPE == EXAONE_2_4B
constexpr int   MODEL_DIM         = 2560;
constexpr int   NUM_ATTN_HEADS    = 32;
constexpr int   NUM_KV_HEADS      = 8;
constexpr int   INTERMEDIATE_SIZE = 7168;
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 80;
constexpr int   VOCAB_SIZE        = 102400;
constexpr float ATTN_SCALE        = 0.11180339887498949f; // 1 / sqrt(80)
constexpr float RMS_EPS           = 1e-5f;

#define ATTN_IMPL ATTN_IMPL_2x4x1
#define A_FUNC    A_SILU

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
// all Q8_0: 4-bit formats lose too much accuracy on this checkpoint
#define QUANT_TYPE __Q8_0__
constexpr int   PARALLEL_ROWS       = 32;
// keep the low bf16 limb of each group sum: chat prompts drift from BF16 without it
#define QMM_LIMB_PRECISION 1
#endif

#endif // __EXAONE_2_4B_H__
