// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file muse-glimmer-30b.h
///@brief Muse-Glimmer-1.5-30B, the 8-row verify layer (one decoder layer, L_TOKENS rows)
///
/// Same model as ../../dense_decoding/models/muse-glimmer-30b.h, which is the
/// reference for the math:
///   xn = rms(x, 1e-5) * w_in                       (w stored as 1+w)
///   q/k/v/g = xn W^T;  q = rms_h(q)*q_norm, k = rms_h(k)*k_norm (1e-5)
///   RoPE (NEOX, theta 5e5, all 128 dims) on sliding-window layers, NoPE on
///   l%4==3: the host hands NoPE layers cos = 1, sin = 0.
///   o = (attn * sigmoid(g)) Wo^T
///   x += rms(o, 1e-8) * w_post_attn;  xn = rms(x, 1e-5) * w_pre_ffn
///   h = silu(xn Wg^T) * (xn Wu^T) Wd^T;  x += rms(h, 1e-8) * w_post_ffn
/// The 2 real kv heads are duplicated to 4 by the host (dup head j is original
/// head j/2), which gives one kv head and 8 q heads per attention CU.
/// The 2048-token sliding window: the host streams only the keys some row of
/// the pass can see and passes the front-mask base in the attention RTP word
/// (kernels/attn_qk.cc).
#ifndef __MUSE_GLIMMER_30B_H__
#define __MUSE_GLIMMER_30B_H__

#if MODEL_TYPE == MUSE_GLIMMER_30B
constexpr int   MODEL_DIM         = 6656;
constexpr int   NUM_ATTN_HEADS    = 32;
// 2 real kv heads, duplicated to 4 by the host (kv rows and kv cache).
constexpr int   NUM_KV_HEADS      = 4;
constexpr int   INTERMEDIATE_SIZE = 19968;
// One GLU slice is one proj round (16 cores x 32 rows = 512 values): the
// weight blob orders the up/gate rows [up 256 | gate 256] per round.
constexpr int   GLU_SLICE         = 512;
constexpr int   DH                = 128;
// Full rotary: rope.cc rotates all DH dims (NEOX halves of 64).
constexpr int   ROPE_DIM          = 128;
constexpr int   VOCAB_SIZE        = 202048;   // unused here (no LM head)
constexpr float ATTN_SCALE        = 0.08838834764831845f;  // DH^-0.5

#define QUANT_TYPE __Q4_K__
// 32/4 = 8 q heads per (duplicated) kv head: one 1x8x1 segment, no pad heads.
#define ATTN_IMPL ATTN_IMPL_1x8x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM
// The input / pre-FFN norms and the per-head q/k norms.
#define RMS_EPS        1e-5f
// The post-attention / post-FFN sandwich norms.
#define POST_NORM_EPS  1e-8f
#define HAS_SANDWICH_NORM

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;
#endif

#endif // __MUSE_GLIMMER_30B_H__
