// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file gemma4-26b-a4b.h
///@brief Model parameters for google/gemma-4-26B-A4B-it: Gemma4 attention
/// (sliding + global layers) with a dense MLP and a routed MoE in parallel.
#ifndef __GEMMA4_26B_A4B_H__
#define __GEMMA4_26B_A4B_H__

#if MODEL_TYPE == GEMMA4_26B_A4B
constexpr int   MODEL_DIM         = 2816;
// o_proj, dense down and the MoE sum come out in whole proj rounds (16 cores x
// 32 rows = 512); the host pads those weights with zero rows to this size, and
// rms reads every residual input at this length.
constexpr int   MODEL_DIM_PAD     = 3072;
constexpr int   NUM_ATTN_HEADS    = 16;
constexpr int   NUM_KV_HEADS      = 2;     // global layers (k_eq_v: K and V share k_proj)
constexpr int   SWA_NUM_KV_HEADS  = 8;
constexpr int   DH                = 512;   // global head dim
constexpr int   SWA_DH            = 256;
constexpr int   VOCAB_SIZE        = 262144;
constexpr float RMS_EPS           = 1e-6f;

// ---- dense MLP (runs beside the MoE) ----
// 2112 wide, zero-padded to 2304 = 9 GLU slices of [up 256 | gate 256]
constexpr int   DENSE_SIZE        = 2304;
constexpr int   GLU_SLICE         = 512;
constexpr int   UP_GATE_OUTDIM_REORDEER = 256;         // dense: up (or gate) rows per round

// ---- MoE ----
// experts are 704 wide, zero-padded to 768 so that one proj column round
// (4 cores x 32 rows) is [up 64 | gate 64] of one expert: 12 rounds
constexpr int   INTERMEDIATE_SIZE = 768;
constexpr int   EXP_UP_GATE_OUTDIM_REORDER = 64;       // routed: up (or gate) rows per column per round
constexpr int   NUM_EXPERTS       = 128;
constexpr int   NUM_ACT_EXPERTS   = 8;
// layers the router keeps a weight base address for (num_hidden_layers)
constexpr int   MAX_LAYERS        = 30;

#define QUANT_TYPE __Q4_K__
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define SWA_ATTN_IMPL ATTN_IMPL_4x2x1
// global layers: each KV head's 8 Q heads fill one 1x8x1 pass
#define GLOBAL_Q_PASSES_PER_CU 1
#define A_FUNC    A_GELU
#define HAS_QK_NORM

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;

constexpr int   PROJ_X_SLICE = QXNX_COL_BLOCK_SIZE;
// for decode reorder only
constexpr int router_weight_row_block= 32;
constexpr int router_weight_col_block = 256;
#endif

#endif // __GEMMA4_26B_A4B_H__
