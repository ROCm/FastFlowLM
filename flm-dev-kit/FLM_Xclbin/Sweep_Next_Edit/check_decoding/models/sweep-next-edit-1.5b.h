// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file sweep-next-edit-1.5b.h
///@brief Model parameters for Sweep Next-Edit 1.5B (Qwen2.5-Coder fine-tune), as packed by FLM_Q4NX_Converter -f sweep-next-edit
#ifndef __SWEEP_NEXT_EDIT_1_5B_H__
#define __SWEEP_NEXT_EDIT_1_5B_H__

#if MODEL_TYPE == SWEEP_NEXT_EDIT_1_5B
constexpr int   MODEL_DIM         = 1536;
constexpr int   NUM_ATTN_HEADS    = 12;
constexpr int   NUM_KV_HEADS      = 4;      // 2 in the checkpoint, each repeated once by the converter
constexpr int   INTERMEDIATE_SIZE = 9216;   // 8960 zero-padded by the converter
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 128;
constexpr int   VOCAB_SIZE        = 43839;
constexpr float ATTN_SCALE        = 0.08838834764831843f;  // DH^-0.5
constexpr float RMS_NORM_EPS      = 1e-6f;

#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QKV_BIAS

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
#define QUANT_TYPE __Q8_0__
constexpr int   PARALLEL_ROWS       = 32;
#endif

#endif // __SWEEP_NEXT_EDIT_1_5B_H__
