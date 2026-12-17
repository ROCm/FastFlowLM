// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file flint-dense.h
///@brief Model parameters for RecursiveSI Flint 1.1 (flint), dense layers
///
/// Layers 0 and 1 are dense (config mlp_only_layers = [0, 1]); layers 2-48 are
/// MoE and run on ../moe_decoding.  Both dense layers are full-attention NoPE
/// layers: the host gives them cos = 1, sin = 0, so the RoPE tile only runs the
/// q/k norms (before RoPE, like Qwen3).
///
/// Every layer has a learned attention sink per q head (HAS_SINKS): the RoPE
/// tile appends the 8 sinks of a KV group to that group's q, attn_qk starts its
/// running max at the sink and attn_kv its denominator at 1.
#ifndef __FLINT_DENSE_H__
#define __FLINT_DENSE_H__

#if MODEL_TYPE == FLINT_40B_A2_5B_DENSE
constexpr int   MODEL_DIM         = 2048;
constexpr int   NUM_ATTN_HEADS    = 32;
constexpr int   NUM_KV_HEADS      = 4;
constexpr int   INTERMEDIATE_SIZE = 6144;
// one GLU slice is one proj round (16 cores x 32 rows = 512 values): the host
// orders the up/gate rows [up 256 | gate 256] per round, as moe_decoding's
// shared expert.
constexpr int   GLU_SLICE         = 512;
constexpr int   DH                = 128;
constexpr int   VOCAB_SIZE        = 150144;
constexpr float ATTN_SCALE        = 0.08838834764831845f;  // DH^-0.5

// 4 KV heads -> 1 KV head per attention CU, and 32/4 = 8 Q heads per group:
// exactly one 1x8x1 segment, so no pad heads (iron q_heads_padding = 8).
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM
#define HAS_SINKS

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
// FLM_Q4NX_Converter configs/flint.json: Q4_K, 4736-byte 32x256 blocks, plain
// column major.  lm_head is Q8_0, so do NOT run this build's LM-head mode on it.
#define QUANT_TYPE __Q4_K__
constexpr int   PARALLEL_ROWS       = 32;
#endif

#endif // __FLINT_DENSE_H__
