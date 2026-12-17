// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file typedef.hpp
///@brief Define the typedefs for the kernels
#ifndef __COMMON_HPP__
#define __COMMON_HPP__

#include <type_traits>
#include <aie_api/aie.hpp>

typedef bfloat16 bf16;

constexpr int   QXNX_ROW_BLOCK_SIZE = 32;
constexpr int   QXNX_COL_BLOCK_SIZE = 256;
constexpr int   GGML_GROUP_SIZE     = 32;

// A packed q4_k column holds the block's whole row span, so the quants are
// column major with PARALLEL_ROWS nibbles per column.
constexpr int PARALLEL_ROWS = QXNX_ROW_BLOCK_SIZE;

constexpr bfloat16 exp_scale = 1.44269504089;
// The tile of dequant_mm_bfp16_rtm2_glu_512x512x512 with K in steps of one Q4_K
// block: Gemma4-26B-A4B's K (Din) are odd multiples of 256 (2816, 2304, the
// experts' 768), so a dispatch runs Din / 256 k tiles (K_div_k[0]). The host
// shortens a dispatch to m rows per core row (K_div_k[1] = m / 16).
constexpr int NPU_M_TILE = 128;
constexpr int NPU_K_TILE = 256;
constexpr int NPU_N_TILE = 64;
constexpr int m_slice = 16;
constexpr int k_slice = QXNX_COL_BLOCK_SIZE;
constexpr int n_slice = QXNX_ROW_BLOCK_SIZE;
constexpr int y_slice = 256;
constexpr int y_num = NPU_M_TILE * NPU_N_TILE / y_slice;

#endif
