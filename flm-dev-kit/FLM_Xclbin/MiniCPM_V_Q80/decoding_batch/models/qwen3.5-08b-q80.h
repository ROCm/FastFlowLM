// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

///@file qwen3.5-08b-q80.h
///@brief Define the model parameters for the qwen3.5-08b shape with Q8_0 projections and lm_head, bf16 alpha/beta (MiniCPM-V-4.7-1B Q8_0)
#ifndef __QWEN3_5_08B_Q80_H__
#define __QWEN3_5_08B_Q80_H__

#if MODEL_TYPE == QWEN3_5_08B_Q80
constexpr int   MODEL_DIM         = 1024;
constexpr int   NUM_ATTN_HEADS    = 8;
constexpr int   NUM_KV_HEADS      = 2;
constexpr int   INTERMEDIATE_SIZE = 3584;
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 256;
constexpr int   VOCAB_SIZE        = 248320;
constexpr int   ROPE_DIM          = 64;
constexpr int   L_Q_HEAD_DIM      = 128;
constexpr int   L_V_HEAD_DIM      = 128;
constexpr int   L_QK_HEADS        = 16;
constexpr int   L_V_HEADS         = 16;
constexpr int   LAYER_PERIOD      = 4;
constexpr float ATTN_SCALE        = 0.0625f;
constexpr float LINEAR_ATTN_SCALE = 0.08838834764831845f;

#define QUANT_TYPE __Q8_0__
#define AB_QUANT_TYPE __BF16__
#define ATTN_IMPL ATTN_IMPL_2x4x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;
constexpr int   BF16_COL_BLOCK_SIZE = 64;
#endif

#endif // __QWEN3_5_08B_Q80_H__