// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file qwen3-tts-talker.h
///@brief Qwen3-TTS-12Hz-1.7B talker (CustomVoice and Base): the qwen3-asr-1.7b-mix.h layer with a 3072-row codec head
///
/// Same shape and mixed 4/8-bit units as qwen3-asr-1.7b-mix.h (q/k/o/gate/up Q4_1, v_proj and down_proj Q8_0); the codec
/// head (vocab 3072, padded to 4096 rows) is Q8_0 too. The host packs the units the same way (FLM_DLL/detail/qwen3_tts_npu).
#ifndef __QWEN3_TTS_TALKER_H__
#define __QWEN3_TTS_TALKER_H__

#if MODEL_TYPE == QWEN3_TTS_TALKER
constexpr int   MODEL_DIM         = 2048;
constexpr int   NUM_ATTN_HEADS    = 16;
constexpr int   NUM_KV_HEADS      = 8;
constexpr int   INTERMEDIATE_SIZE = 6144;
constexpr int   GLU_SLICE         = 1024;
constexpr int   DH                = 128;
constexpr int   VOCAB_SIZE        = 3072;
constexpr float ATTN_SCALE        = 0.08838834764831843f;

#define ATTN_IMPL ATTN_IMPL_2x4x1
#define A_FUNC    A_SILU
#define HAS_QK_NORM

constexpr int   Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int   Q4NX_COL_BLOCK_SIZE = 256;
constexpr int   Q4NX_GROUP_SIZE     = 32;
#define QUANT_TYPE __Q41_Q80_MIX__
constexpr int   PARALLEL_ROWS       = 32;
#define QMM_LIMB_PRECISION 1
#define MIX_V_Q8    1
#define MIX_DOWN_Q8 1
#define MIX_HEAD_Q8 1
#endif

#endif // __QWEN3_TTS_TALKER_H__
