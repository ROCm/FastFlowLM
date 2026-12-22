// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file qwen3.5-9b.h
///@brief Define the model parameters for the qwen3.5-9b model
#ifndef __QWEN3_5_9B_H__
#define __QWEN3_5_9B_H__

// Full-attention (softmax) layers only; the gated delta-net layers are
// ../gate_delta_net_verify, as for Qwen3.8-27B.
#if MODEL_TYPE == QWEN3_5_9B
constexpr int   MODEL_DIM         = 4096;
constexpr int   NUM_ATTN_HEADS    = 16;
constexpr int   NUM_KV_HEADS      = 4;
constexpr int   INTERMEDIATE_SIZE = 12288;
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 256;
constexpr int   VOCAB_SIZE        = 248320;
constexpr int   ROPE_DIM          = 64;
constexpr float ATTN_SCALE        = 0.0625f;

#define QUANT_TYPE __Q4_K__
#define AB_QUANT_TYPE __Q8_0__
// 16/4 = 4 q heads per group, padded to 8 for the 1x8x1 CU the verify pass uses.
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;
#endif

#endif // __QWEN3_5_9B_H__
