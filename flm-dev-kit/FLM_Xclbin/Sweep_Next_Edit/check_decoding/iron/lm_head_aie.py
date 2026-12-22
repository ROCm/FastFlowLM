# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import os
import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import generate_tile_map, mlir_context
from q4k_mm import lm_head_column, W_PKT_ID, UNITS_PER_SLOT_A

L_TOKENS = int(os.environ.get('CHK_L', '1'))
K_DIM = int(os.environ.get('CHK_K', '1536'))
X_LANES = L_TOKENS


def check_proj_top():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    Q4NX_ROW_BLOCK_SIZE: int = 32
    Q4NX_COL_BLOCK_SIZE: int = 256
    W_BLOCK_SIZE = int(Q4NX_COL_BLOCK_SIZE * Q4NX_ROW_BLOCK_SIZE * 8.5 // 8 // 2)

    w_dtype = np.dtype[bfloat16]
    x_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            x_ty = mctx.data_ty('x_ty', (X_LANES * Q4NX_COL_BLOCK_SIZE, 1), x_dtype)
            w_ty = mctx.data_ty('w_ty', (W_BLOCK_SIZE, 1), w_dtype)
            y_ty = mctx.data_ty('y_ty', (L_TOKENS * Q4NX_ROW_BLOCK_SIZE, 1), y_dtype)
            w_mem_ty = mctx.data_ty('w_mem_ty', (W_BLOCK_SIZE * 2, 1), w_dtype)
            wa_mem_ty = mctx.data_ty('wa_mem_ty', (W_BLOCK_SIZE * 2 * UNITS_PER_SLOT_A, 1), w_dtype)
            y_mem_ty = mctx.data_ty('y_mem_ty', (L_TOKENS * Q4NX_ROW_BLOCK_SIZE * total_rows, 1), y_dtype)
            x_mem_ty = mctx.data_ty('x_mem_ty', (X_LANES * K_DIM, 1), x_dtype)

            mctx.parameter('W_BLOCK_SIZE', W_BLOCK_SIZE)
            mctx.parameter('Q4NX_ROW_BLOCK_SIZE', Q4NX_ROW_BLOCK_SIZE)
            mctx.parameter('L_TOKENS', L_TOKENS)
            mctx.parameter('X_LANES', X_LANES)
            mctx.parameter('X_BLOCK_SIZE', X_LANES * Q4NX_COL_BLOCK_SIZE)
            mctx.parameter('K_BLOCKS', K_DIM // Q4NX_COL_BLOCK_SIZE)
            mctx.parameter('ROUNDS', 0)

            mctx.func("qmm", [mctx.y_ty, mctx.y_ty, mctx.w_ty, mctx.w_ty, mctx.x_ty, mctx.x_ty])

            for c in range(total_cols):
                cores = [CT[i][c] for i in range(total_rows)]
                if c == 0:
                    lm_head_column(cores, MT[c], IT[c], mctx, w_pkt_id = W_PKT_ID)
                else:
                    lm_head_column(cores, MT[c], IT[c], mctx)

        print(ctx.module)


if __name__ == '__main__':
    check_proj_top()
