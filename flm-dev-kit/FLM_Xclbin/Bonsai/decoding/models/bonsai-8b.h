// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file bonsai-8b.h
///@brief Bonsai-8B (Qwen3-8B shape, 1-bit Q1_0 weights), S2 probe shape
///
/// BONSAI_8B is the 1-bit build, BONSAI_8B_Q4K the same shape on the Q4_K path
/// (timing baseline only). Both use 4 KV heads instead of the model's 8: the
/// copied attention cores only run ATTN_IMPL_1x8x1 (one KV head per CU).
#ifndef __BONSAI_8B_H__
#define __BONSAI_8B_H__

#if MODEL_TYPE == BONSAI_8B || MODEL_TYPE == BONSAI_8B_Q4K
constexpr int   MODEL_DIM         = 4096;
constexpr int   NUM_ATTN_HEADS    = 32;
constexpr int   NUM_KV_HEADS      = 4;
constexpr int   INTERMEDIATE_SIZE = 12288;
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 128;
constexpr int   VOCAB_SIZE        = 151936;
constexpr float ATTN_SCALE        = 0.08838834764831843f;

#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
constexpr int   PARALLEL_ROWS       = 32;
#define QMM_LIMB_PRECISION 1
#endif

#if MODEL_TYPE == BONSAI_8B
#define QUANT_TYPE __Q1_0__
// blocks per weight buffer, from the Makefile (Q1_XW); iron/models/bonsai.py reads the same
#ifndef QMM_X_PER_W
#define QMM_X_PER_W 4
#endif
#endif

#if MODEL_TYPE == BONSAI_8B_Q4K
#define QUANT_TYPE __Q4_K__
#endif

#endif // __BONSAI_8B_H__
