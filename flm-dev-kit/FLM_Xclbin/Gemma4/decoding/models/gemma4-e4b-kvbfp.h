// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file gemma4-e4b-kvbfp.h
///@brief Define the model parameters for the gemma4-e4b model with 8-bit block-float (kvbfp) global KV cache
#ifndef __GEMMA4_E4B_KVBFP_H__
#define __GEMMA4_E4B_KVBFP_H__

#if MODEL_TYPE == GEMMA4_E4B_KVBFP
constexpr int   MODEL_DIM         = 2560;
constexpr int   NUM_ATTN_HEADS    = 8;
constexpr int   NUM_KV_HEADS      = 2;
constexpr int   INTERMEDIATE_SIZE = 10240;
constexpr int   GLU_SLICE         = 1024;
constexpr int   PLI_D             = 256; // PLI stands for Per Layer Input
constexpr int   SWA_DH            = 256;
constexpr int   DH                = 512;
constexpr int   VOCAB_SIZE        = 262144;
constexpr float SWA_ATTN_SCALE    = 0.0625f;
constexpr float ATTN_SCALE        = 1.0f;
constexpr float PER_LAYER_MODEL_PROJECTION_SCALE = 0.7071067811865476f;
constexpr float PER_LAYER_INPUT_SCALE            = 0.01976423537605237f;

#define ATTN_IMPL ATTN_IMPL_2x4x1
#define A_FUNC    A_GELU
#define HAS_QK_NORM
#define GLOBAL_KVBFP 1
#define KVBFP_KVH    2
#define KVBFP_SPLIT  2

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;

constexpr int   BF16_PROJ_M_BLOCK = 32;
constexpr int   BF16_PROJ_K_BLOCK = 256;
#endif

#endif // __GEMMA4_E4B_KVBFP_H__
