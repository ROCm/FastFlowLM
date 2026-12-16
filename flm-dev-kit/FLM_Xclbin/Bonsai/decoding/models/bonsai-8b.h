// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file bonsai-8b.h
///@brief Bonsai-8B (Qwen3-8B shape, 1-bit Q1_0 weights)
///
/// BONSAI_8B is the 1-bit build, BONSAI_8B_Q4K the same shape on the Q4_K path
/// (timing baseline only). 8 KV heads: ATTN_IMPL_2x4x1, two KV heads per CU.
/// K/V: host-packed bfp16 chunks + the newest chunk bf16 (default, Makefile KV=bfp16), or plain bf16
/// with DECODE_KV_BF16 (Makefile KV=bf16, the reference build).
#ifndef __BONSAI_8B_H__
#define __BONSAI_8B_H__

#if MODEL_TYPE == BONSAI_8B || MODEL_TYPE == BONSAI_8B_Q4K
constexpr int   MODEL_DIM         = 4096;
constexpr int   NUM_ATTN_HEADS    = 32;
constexpr int   NUM_KV_HEADS      = 8;
constexpr int   INTERMEDIATE_SIZE = 12288;
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 128;
constexpr int   VOCAB_SIZE        = 151669;
constexpr float ATTN_SCALE        = 0.08838834764831843f;

#define ATTN_IMPL ATTN_IMPL_2x4x1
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
#define QMM_X_PER_W 1
#endif
#endif

#if MODEL_TYPE == BONSAI_8B_Q4K
#define QUANT_TYPE __Q4_K__
#endif

#endif // __BONSAI_8B_H__
