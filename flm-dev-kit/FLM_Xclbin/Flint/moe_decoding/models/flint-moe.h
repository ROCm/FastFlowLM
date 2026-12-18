// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file flint-moe.h
///@brief Model parameters for RecursiveSI Flint 1.1 (flint), sparse (MoE) layers 2..48
///
/// Layers 0 and 1 are dense and run on ../dense_decoding. Every layer has q/k
/// RMS norms (before RoPE) and a learned attention sink per q head (HAS_SINKS):
/// the RoPE tile appends a CU's 16 sink lanes (8 sinks + 8 pad) behind that
/// CU's q, attn_qk starts its running max at the sink and attn_kv its
/// denominator at 1. NoPE layers get cos = 1, sin = 0 from the host.
#ifndef __FLINT_MOE_H__
#define __FLINT_MOE_H__

#if MODEL_TYPE == FLINT_40B_A2_5B
constexpr int   MODEL_DIM         = 2048;
constexpr int   NUM_ATTN_HEADS    = 32;
// 4 KV heads, one per attention CU
constexpr int   NUM_KV_HEADS      = 4;
constexpr int   DH                = 128;
constexpr int   ROPE_DIM          = 128;               // full RoPE (NEOX)
constexpr float ATTN_SCALE        = 0.08838834764831845f; // 1 / sqrt(DH)
constexpr float RMS_EPS           = 1e-6f;

// ---- MoE ----
// 256 experts of 512, top 6, plus a 1024-wide shared expert. 6 experts do not
// split over the 4 proj columns, so the routed path works on half experts: the
// host stores expert e as two 256-wide slots 2e and 2e + 1 (up/gate rows and
// down columns [0, 256) and [256, 512)), and the router emits both slots of each
// chosen expert with the expert's weight. SwiGLU is elementwise over its width,
// so the two halves' down outputs sum to the whole expert's.
//   routed slot:   per column (one slot each) [up 64 | gate 64] per proj round, 4 rounds
//   shared expert: [up 256 | gate 256] per proj round, 4 rounds
constexpr int   INTERMEDIATE_SIZE = 256;               // one routed slot (half an expert)
constexpr int   SHARED_INTERMEDIATE_SIZE = 1024;
constexpr int   GLU_SLICE         = 512;
constexpr int   UP_GATE_OUTDIM_REORDEER = 256;         // shared: up (or gate) rows per round
constexpr int   EXP_UP_GATE_OUTDIM_REORDER = 64;       // routed: up (or gate) rows per column per round
constexpr int   NUM_EXPERTS       = 256;               // router logits
constexpr int   ROUTER_TOP_K      = 6;
constexpr int   NUM_ACT_EXPERTS   = 2 * ROUTER_TOP_K;  // routed slots, 3 rounds of 4 columns
// router: sigmoid scores, top 6 (no bias; the host writes zeros), weight = score / sum
constexpr float ROUTER_SCALING    = 1.0f;
// layers the router keeps a weight base address for (num_hidden_layers)
constexpr int   MAX_LAYERS        = 49;

#define QUANT_TYPE __Q4_K__
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM
#define HAS_SINKS

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;

constexpr int   PROJ_X_SLICE = QXNX_COL_BLOCK_SIZE;
// for decode reorder only
constexpr int router_weight_row_block= 32;
constexpr int router_weight_col_block = 256;
#endif

#endif // __FLINT_MOE_H__
