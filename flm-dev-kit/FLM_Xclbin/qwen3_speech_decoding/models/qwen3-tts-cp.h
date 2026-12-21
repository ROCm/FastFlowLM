// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file qwen3-tts-cp.h
///@brief Qwen3-TTS-12Hz-1.7B code predictor (CustomVoice and Base): the qwen3-0.6b.h layer in Q8_0 with a 2048-row head
///
/// 5 layers of the Qwen3-0.6B shape; every projection and the 15 heads (vocab 2048) are Q8_0 as packaged, with the
/// Q8_0 settings of qwen3-asr-1.7b.h. The host packs the blocks (FLM_DLL/detail/qwen3_tts_npu/npu).
#ifndef __QWEN3_TTS_CP_H__
#define __QWEN3_TTS_CP_H__

#if MODEL_TYPE == QWEN3_TTS_CP
constexpr int   MODEL_DIM         = 1024;
constexpr int   NUM_ATTN_HEADS    = 16;
constexpr int   NUM_KV_HEADS      = 8;
constexpr int   INTERMEDIATE_SIZE = 3072;
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 128;
constexpr int   VOCAB_SIZE        = 2048;
constexpr float ATTN_SCALE        = 0.08838834764831843f;

#define ATTN_IMPL ATTN_IMPL_2x4x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
#define QUANT_TYPE __Q8_0__
constexpr int   PARALLEL_ROWS       = 32;
#define QMM_LIMB_PRECISION 1
#endif

#endif // __QWEN3_TTS_CP_H__
