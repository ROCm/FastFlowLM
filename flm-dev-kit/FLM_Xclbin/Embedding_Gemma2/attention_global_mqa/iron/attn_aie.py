# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
import aie.dialects.aiex as aiex
from aie.dialects import memref

from utils import connect_dma, generate_tile_map, mlir_context
from attn_tile import attn_pair, attn_memtile

# embedding_gemma2 global layers: bidirectional attention, 4 q heads sharing one kv head of 512 (MQA). A core takes 16 query
# rows of one head per round (a round is 128 positions x 4 heads). The cores of a row pair (tile rows 2 / 3, 4 / 5) read
# each other's input buffers. One K / V^T stream feeds all 32 cores: memtile 3 broadcasts to the 16 lower tiles port a
# (core S2MM 0: q, then the even K pieces) and port b (S2MM 1: q, then the even V^T pieces), memtile 4 the odd pieces to
# the 16 upper tiles, all in 2304-byte pieces.
def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d = 512
    lq = 16
    lk = 16
    lq_ct = 16
    lk_block = 128
    piece_bytes = 2304
    mem_piece_bytes = 8 * piece_bytes   # one memtile buffer: a 16-key K tile x 2 (128 keys x 128 dh), or 8 V^T pieces
    mem_slots = 2

    bf16_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[np.float32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            q_ty = mctx.data_ty('q_ty', (lq_ct * d * 9 // 8 // 2,), bf16_dtype)
            piece_ty = mctx.data_ty('piece_ty', (piece_bytes // 2,), bf16_dtype)
            mem_piece_ty = mctx.data_ty('mem_piece_ty', (mem_piece_bytes // 2,), bf16_dtype)

            o_ty = mctx.data_ty('o_ty', (64, ), bf16_dtype)
            o_mem_ty = mctx.data_ty('o_mem_ty', (lq_ct * 4, d), bf16_dtype)
            s_ty = mctx.data_ty('s_ty', (lq_ct, lk_block), bf16_dtype)
            p_ty = mctx.data_ty('p_ty', (piece_bytes // 2,), bf16_dtype)
            m_ty = mctx.data_ty('m_ty', (lq_ct, lk), bf16_dtype)
            y_ty = mctx.data_ty('y_ty', (lq_ct, d), y_dtype)
            acc_ty = mctx.data_ty('acc_ty', (lq * lk,), y_dtype)
            L_ty = mctx.data_ty('L_ty', (8,), np.dtype[np.int32])

            mctx.parameter('lq_ct', lq_ct)
            mctx.parameter('d', d)
            mctx.parameter('mem_slots', mem_slots)
            mctx.func("attn", [o_ty, o_ty, q_ty, piece_ty, piece_ty, piece_ty, piece_ty, piece_ty, piece_ty, piece_ty, piece_ty,
                               s_ty, p_ty, m_ty, y_ty, acc_ty, L_ty, L_ty, T.i32(), T.i32()])

            attn_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]

            for j in range(total_cols):
                for i in (0, 2):
                    attn_pair(attn_core[i][j], attn_core[i + 1][j], mctx)

            for j in range(total_cols):
                attn_memtile(MT[j], mctx, has_input = j in (3, 4))

            # shim / memtile 3 -> the 16 lower tiles (even pieces), shim / memtile 4 -> the 16 upper tiles (odd pieces), one
            # stream per port
            for m, rows in ((3, (0, 2)), (4, (1, 3))):
                connect_dma(IT[m], MT[m], 0, 0)
                connect_dma(IT[m], MT[m], 1, 1)
                for c in range(total_cols):
                    for i in rows:
                        connect_dma(MT[m], attn_core[i][c], 0, 0)
                        connect_dma(MT[m], attn_core[i][c], 1, 1)

            # o_out: memtile 2 j takes rows 0 and 1 of columns 2 j, 2 j + 1 (64 positions of head j), memtile 2 j + 1 rows 2, 3
            for j in range(4):
                connect_dma(attn_core[0][2 * j], MT[2 * j], 0, 2)
                connect_dma(attn_core[0][2 * j + 1], MT[2 * j], 0, 3)
                connect_dma(attn_core[1][2 * j], MT[2 * j], 0, 4)
                connect_dma(attn_core[1][2 * j + 1], MT[2 * j], 0, 5)

                connect_dma(attn_core[2][2 * j], MT[2 * j + 1], 0, 2)
                connect_dma(attn_core[2][2 * j + 1], MT[2 * j + 1], 0, 3)
                connect_dma(attn_core[3][2 * j], MT[2 * j + 1], 0, 4)
                connect_dma(attn_core[3][2 * j + 1], MT[2 * j + 1], 0, 5)
            for j in range(total_cols):
                connect_dma(MT[j], IT[j], 5, 0)

        print(ctx.module)

if __name__ == "__main__":
    flow_arch()
