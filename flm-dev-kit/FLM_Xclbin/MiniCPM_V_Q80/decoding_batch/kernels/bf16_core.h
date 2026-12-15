// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef __BF16_CORE_H__
#define __BF16_CORE_H__
#include "aie_kernel_utils.h"
#include "model_spec.h"
#include "aie_array_layout.h"

#if QUANT_TYPE == __BF16__ || AB_QUANT_TYPE == __BF16__

/// @brief y += W x for one bf16 weight block (PARALLEL_ROWS rows x BF16_COL_BLOCK_SIZE columns, column major).
///
/// One MAC per column: the column's PARALLEL_ROWS weights times x[t], summed in fp32. The products of two
/// bf16 values are exact in fp32, so the only rounding is the fp32 sum. y stays fp32 in memory between blocks.
__attribute__((noinline)) void _BF16_x_bf16(
    float * c,
    const bf16 * x,
    const bf16_block_t * w_buffer
) {
    static_assert(PARALLEL_ROWS == QXNX_ROW_BLOCK_SIZE);
    static constexpr int cols = BF16_COL_BLOCK_SIZE;

    const bf16 * it_w = w_buffer->w;

    aie::accum<accfloat, PARALLEL_ROWS> c_accum;
    c_accum.from_vector(aie::load_v<PARALLEL_ROWS>(c));

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE( cols, cols )
    AIE_LOOP_UNROLL( 8 )
    for (int t = 0; t < cols; t++) {
        aie::vector<bf16, PARALLEL_ROWS> w_col = aie::load_v<PARALLEL_ROWS>(it_w);
        it_w += PARALLEL_ROWS;
        c_accum = aie::mac(c_accum, w_col, x[t]);
    }

    aie::store_v(c, c_accum.template to_vector<float>());
}

#endif

#endif // __BF16_CORE_H__
