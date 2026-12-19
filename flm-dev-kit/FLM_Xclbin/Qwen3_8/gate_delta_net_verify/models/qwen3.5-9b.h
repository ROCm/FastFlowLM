// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file qwen3.5-9b.h
///@brief Define the model parameters for the qwen3.5-9b model
#ifndef __QWEN3_5_9B_H__
#define __QWEN3_5_9B_H__

// Delta-net (linear attention) layers only; the full-attention layers are
// ../gated_attention_verify, as for Qwen3.8-27B.
#if MODEL_TYPE == QWEN3_5_9B
constexpr int   MODEL_DIM         = 4096;
constexpr int   INTERMEDIATE_SIZE = 12288;
constexpr int   GLU_SLICE         = 1024;
constexpr int   VOCAB_SIZE        = 248320;
constexpr int   L_Q_HEAD_DIM      = 128;
constexpr int   L_V_HEAD_DIM      = 128;
constexpr int   L_QK_HEADS        = 16;
constexpr int   L_V_HEADS         = 32;
constexpr float LINEAR_ATTN_SCALE = 0.08838834764831845f;

#define QUANT_TYPE __Q4_K__
#define AB_QUANT_TYPE __Q8_0__
#define A_FUNC    A_SILU

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;
#endif

#endif // __QWEN3_5_9B_H__
