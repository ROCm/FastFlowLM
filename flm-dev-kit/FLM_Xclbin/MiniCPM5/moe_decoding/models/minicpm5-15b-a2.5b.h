// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file minicpm5-15b-a2.5b.h
///@brief Model parameters for openbmb/MiniCPM5-15B-A2.5B (minicpm5_moe), sparse (MoE) layers 1..27
#ifndef __MINICPM5_15B_A2_5B_H__
#define __MINICPM5_15B_A2_5B_H__

#if MODEL_TYPE == MINICPM5_15B_A2_5B
constexpr int   MODEL_DIM         = 2048;
constexpr int   NUM_ATTN_HEADS    = 32;
// the model has 2 KV heads; the host duplicates the k/v weight rows as
// [h0, h0, h1, h1], so each of the 4 attention CUs holds one KV head
constexpr int   NUM_KV_HEADS      = 4;
constexpr int   DH                = 128;
constexpr int   ROPE_DIM          = 128;               // full RoPE (NEOX)
constexpr float ATTN_SCALE        = 0.08838834764831845f; // 1 / sqrt(DH)
constexpr float RMS_EPS           = 1e-6f;

// ---- MoE ----
// Experts and the shared expert are 512 wide. One GLU slice is one proj round:
// 16 cores x 32 rows = 512 values, and the host orders the up/gate weight rows
// so that every round holds matching up and gate rows:
//   shared expert: [up 256 | gate 256]                       -> 256 h per round, 2 rounds
//   routed experts: per column (one expert each) [up 64 | gate 64]
//                   -> 64 h per expert per round, 8 rounds
constexpr int   INTERMEDIATE_SIZE = 512;
constexpr int   GLU_SLICE         = 512;
constexpr int   UP_GATE_OUTDIM_REORDEER = 256;         // shared: up (or gate) rows per round
constexpr int   EXP_UP_GATE_OUTDIM_REORDER = 64;       // routed: up (or gate) rows per column per round
constexpr int   NUM_EXPERTS       = 160;
constexpr int   NUM_ACT_EXPERTS   = 16;
// router: sigmoid scores, top 16 of (score + fp32 bias), weight = score / sum * this
constexpr float ROUTER_SCALING    = 3.66f;
// layers the router keeps a weight base address for (num_hidden_layers)
constexpr int   MAX_LAYERS        = 28;
// Layers 0 .. FIRST_K_DENSE - 1 are dense (SwiGLU, 8192 wide) and run on this
// design too: SwiGLU is elementwise over its width, so the 8192-wide MLP is the
// sum of 16 slices of 512, which the host stores as experts 0..15. For these
// layers the router skips routing and picks experts 0..15 with weight 1; the
// host gives them a zero shared expert.
constexpr int   FIRST_K_DENSE     = 1;
static_assert(NUM_ACT_EXPERTS * INTERMEDIATE_SIZE == 8192, "dense width must be top-k x expert width");

#define QUANT_TYPE __Q4_K__
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
// no q/k norm; attention output is gated: o_in = attn * sigmoid(x @ W_gate)

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;

constexpr int   PROJ_X_SLICE = QXNX_COL_BLOCK_SIZE;
// for decode reorder only
constexpr int router_weight_row_block= 32;
constexpr int router_weight_col_block = 256;
#endif

#endif // __MINICPM5_15B_A2_5B_H__
