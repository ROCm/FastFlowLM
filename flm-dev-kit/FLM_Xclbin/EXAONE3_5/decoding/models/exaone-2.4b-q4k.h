// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file exaone-2.4b-q4k.h
///@brief Model parameters of EXAONE-3.5-2.4B-Instruct with a Q4_K body and a Q8_0 lm_head
#ifndef __EXAONE_2_4B_Q4K_H__
#define __EXAONE_2_4B_Q4K_H__

#if MODEL_TYPE == EXAONE_2_4B_Q4K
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
// layer weights Q4_K (4736-byte blocks); the lm_head is Q8_0 and runs on the same
// cores as padded half blocks (q80_half_block_t)
#define QUANT_TYPE __Q4_K__
constexpr int   PARALLEL_ROWS       = 32;
// two-limb group sums and column sums: decode is memory bound
#define QMM_LIMB_PRECISION 1
#endif

#endif // __EXAONE_2_4B_Q4K_H__
