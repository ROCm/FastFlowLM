// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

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

#define QWEN3_5_4B         0
#define QWEN3_5_2B         1
#define QWEN3_5_9B         2
#define QWEN3_5_08B        3
#define QWEN3_5_OMNI       4
#define QWEN3_5_08B_BF16   5
#define QWEN3_5_08B_Q80    6

#define __Q4_1__           0
#define __Q8_0__           1
#define __Q4_K__           2
#define __BF16__           3

// For each Q4NX block of Q4NX_ROW_BLOCK_SIZEx Q4NX_COL_BLOCK_SIZE
// The data block are in column-major order, with each column being Q4NX_ROW_STRIDE in length, 
//and the next column start after Q4NX_ROW_STRIDE elements.
/*
The data block is the following layout, where index represent the data element index view in 1D array
[0,Q4NX_ROW_STRIDE    , .... (Q4NX_COL_BLOCK_SIZE-1)*Q4NX_ROW_STRIDE],
[1,Q4NX_ROW_STRIDE + 1, .... (Q4NX_COL_BLOCK_SIZE-1)*Q4NX_ROW_STRIDE + 1],
[2,Q4NX_ROW_STRIDE + 2, .... (Q4NX_COL_BLOCK_SIZE-1)*Q4NX_ROW_STRIDE + 2],
...
*/

constexpr int Q4NX_ROW_STRIDE = 16;

constexpr int Q4NX_ROW_STRIDE_SIZE = Q4NX_ROW_STRIDE; // an alias

#ifndef MODEL_TYPE
#define MODEL_TYPE QWEN3_5_OMNI
#endif

#include "../models/qwen3.5-2b.h"
#include "../models/qwen3.5-4b.h"
#include "../models/qwen3.5-9b.h"
#include "../models/qwen3.5-08b.h"
#include "../models/qwen3.5-08b-bf16.h"
#include "../models/qwen3.5-08b-q80.h"
#include "../models/qwen3.5-omni.h"
#endif // __ALL_MODELS_H__