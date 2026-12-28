// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __ALL_MODELS_H__
#define __ALL_MODELS_H__

/// @brief Attention implementation
/// @note 2x4x1: for 8 kv heads
#define ATTN_IMPL_2x4x1 0
/// @brief Attention implementation
/// @note 2x4x1: for 4 kv heads
#define ATTN_IMPL_1x4x1 1
/// @brief Attention implementation
/// @note 1x8x1: for 4 kv heads
#define ATTN_IMPL_1x8x1 2

/// @brief Activation function
#define A_SILU 0
/// @brief Activation function
#define A_GELU 1

/// @brief Projection weight formats (values shared with the generic decoding layer).
///        This unit builds the Q8_0 and Q4_K kernels.
#define __Q4_1__           0
#define __Q8_0__           1
#define __Q4_K__           2
#define __Q4_0__           3
#define __Q41_Q80_MIX__    4

// A Q8_0 weight block is Q4NX_ROW_BLOCK_SIZE x Q4NX_COL_BLOCK_SIZE, packed plain
// column major (PARALLEL_ROWS == Q4NX_ROW_BLOCK_SIZE), as FLM_Q4NX_Converter's
// _pack_q8nx emits it.

#define EXAONE_2_4B          0
#define EXAONE_2_4B_Q4K      1

#ifndef MODEL_TYPE
#define MODEL_TYPE EXAONE_2_4B
#endif

#include "../models/exaone-2.4b.h"
#include "../models/exaone-2.4b-q4k.h"

#endif // __ALL_MODELS_H__
