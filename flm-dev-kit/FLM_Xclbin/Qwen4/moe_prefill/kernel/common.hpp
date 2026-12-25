// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __COMMON_HPP__
#define __COMMON_HPP__

#include <aie_api/aie.hpp>

typedef bfloat16 bf16;

constexpr int QXNX_ROW_BLOCK_SIZE = 32;
constexpr int QXNX_COL_BLOCK_SIZE = 256;
constexpr int GGML_GROUP_SIZE = 32;
constexpr int PARALLEL_ROWS = QXNX_ROW_BLOCK_SIZE;

#endif
