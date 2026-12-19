// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file muse-glimmer-30b.h
///@brief Model parameters for Muse-Glimmer-1.5-30B (text decoder, all 52 layers)
///
/// Dense 30B: D 6656, SwiGLU FFN 19968, 32 q heads over 2 kv heads, DH 128.
/// The host duplicates every kv head (2 -> 4: dup head j is original head j/2),
/// which gives the 1x8x1 attention shape: one kv head and 8 q heads per CU.
///
/// Per layer (one token):
///   xn = rms(x, 1e-5) * w_in                       (w stored as 1+w)
///   q/k/v/g = xn W^T;  q = rms_h(q)*q_norm, k = rms_h(k)*k_norm (1e-5)
///   RoPE (NEOX, theta 5e5) on sliding-window layers, NoPE on l%4==3:
///     the host hands NoPE layers cos = 1, sin = 0.
///   o = (attn * sigmoid(g)) Wo^T      -- sigmoid gate on the gate tile
///   x += rms(o, 1e-8) * w_post_attn;  xn = rms(x, 1e-5) * w_pre_ffn
///   h = silu(xn Wg^T) * (xn Wu^T) Wd^T;  x += rms(h, 1e-8) * w_post_ffn
/// No biases, no sinks.  The 2048-token sliding window is applied by the host
/// (it streams only the last 2048 kv rows and writes that count as L_attn).
#ifndef __MUSE_GLIMMER_30B_H__
#define __MUSE_GLIMMER_30B_H__

#if MODEL_TYPE == MUSE_GLIMMER_30B
constexpr int   MODEL_DIM         = 6656;
constexpr int   NUM_ATTN_HEADS    = 32;
// 2 real kv heads, duplicated to 4 by the host (kv rows and kv cache).
constexpr int   NUM_KV_HEADS      = 4;
constexpr int   INTERMEDIATE_SIZE = 19968;
// one GLU slice is one proj round (16 cores x 32 rows = 512 values): the host
// orders the up/gate rows [up 256 | gate 256] per round.
constexpr int   GLU_SLICE         = 512;
constexpr int   DH                = 128;
// Only used by the LM-head mode, which this build does not have.
constexpr int   VOCAB_SIZE        = 202048;
constexpr float ATTN_SCALE        = 0.08838834764831845f;  // DH^-0.5

// Sigmoid output gate: one gate value per q channel.
constexpr int   DG                = NUM_ATTN_HEADS * DH;

// 4 (duplicated) KV heads -> 1 KV head per attention CU, 32/4 = 8 Q heads per
// group: one 1x8x1 segment, no pad heads (iron q_heads_padding = 8).
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM
// The input / pre-FFN norms and the per-head q/k norms.
#define RMS_EPS        1e-5f
// The post-attention / post-FFN sandwich norms.
#define POST_NORM_EPS  1e-8f
#define HAS_SANDWICH_NORM
#define HAS_ATTN_GATE

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
// FLM_Q4NX_Converter configs/muse_glimmer.json: QAT Q4_K, 4736-byte 32x256
// blocks, plain column major.
#define QUANT_TYPE __Q4_K__
// Two-limb group sums and min-path column sums (kernels/qmm_core.h): at 0 the
// bf16-rounded group sum and the high-limb-only sum x put a ~0.5-1% common
// error on every projection, which 52 layers pile up past 2K tokens.
#define QMM_LIMB_PRECISION 1
constexpr int   PARALLEL_ROWS       = 32;
#endif

#endif // __MUSE_GLIMMER_30B_H__
