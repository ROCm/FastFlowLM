# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Cohere Transcribe 2 Nano decoder row operations (kernel/dec_rows.cc), d = 1024: norms with their residuals, SwiGLU,
# the QK norm with RoPE, the attention of one query per slot over its keys and values, the argmax of the logits.
# ../rowops' dataflow: a column takes a segment of rows, its four cores 256 of the 1024 channels each.
#   x: shim c MM2S0 -> memtile S2MM0 (one row [a | b] of 2 x 1024, ping / pong) -> MM2S0..3 -> core S2MM0 ([a_i | b_i], 2 x 256)
#   w: shim c MM2S1 -> memtile S2MM1 -> MM2S4, broadcast to the 4 cores' S2MM1 (the whole parameter block)
#   y: core MM2S0 -> memtile S2MM2..5 (256 each, one row of 1024) -> MM2S5 -> shim c S2MM0
# The cores of a column also pass a value per row up and down the column (a sum of squares, a maximum): each core has
# an exchange buffer that the core above it reads and writes too.

import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
from aie.dialects import memref

from utils import connect_dma, generate_tile_map, mlir_context
from dec_rows_tile import dec_rows_cu, dec_rows_memtile, W_ROWS, WORK


def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d = 256   # channels per core

    bf = np.dtype[bfloat16]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            x_in_ty = mctx.data_ty('x_in_ty', (2 * d, ), bf)
            work_ty = mctx.data_ty('work_ty', (WORK, ), bf)
            xs_ty = mctx.data_ty('xs_ty', (4, ), np.dtype[np.float32])
            x_mem_ty = mctx.data_ty('x_mem_ty', (1, d * 8), bf)
            w_ty = mctx.data_ty('w_ty', (W_ROWS, d * 4), bf)
            o_ty = mctx.data_ty('o_ty', (d, ), bf)
            o_mem_ty = mctx.data_ty('o_mem_ty', (1, d * 4), bf)
            rtp_ty = mctx.data_ty('rtp_ty', (16,), np.dtype[np.int32])

            mctx.parameter('d', d)
            mctx.func("dec_rows", [o_ty, o_ty, x_in_ty, x_in_ty, work_ty, w_ty, rtp_ty, xs_ty, xs_ty, T.i32()], link_with = "dec_rows.o")

            for j in range(total_cols):
                memref.global_(f"x_{j}", T.memref(1 * d * 8, T.bf16()), sym_visibility = "public")
                memref.global_(f"w_{j}", T.memref(W_ROWS * d * 4, T.bf16()), sym_visibility = "public")
                memref.global_(f"o_{j}", T.memref(1 * d * 4, T.bf16()), sym_visibility = "public")

            for i in range(total_rows):
                for j in range(total_cols):
                    mctx.buffer(f"rtp_dec_rows_{CT[i][j].row}_{CT[i][j].col}", CT[i][j], rtp_ty, use_write_rtp = True)

            for j in range(total_cols):
                xs = [aie.buffer(tile = CT[i][j].tile, datatype = xs_ty, name = f"xs_{CT[i][j].row}_{CT[i][j].col}") for i in range(total_rows)]
                for i in range(total_rows):
                    dec_rows_cu(CT[i][j], mctx, xs[i], xs[max(i - 1, 0)])
                dec_rows_memtile(MT[j], mctx)

            for j in range(total_cols):
                connect_dma(IT[j], MT[j], 0, 0)       # x
                connect_dma(IT[j], MT[j], 1, 1)       # w
                for i in range(total_rows):
                    connect_dma(MT[j], CT[i][j], i, 0)
                    connect_dma(MT[j], CT[i][j], 4, 1)
                    connect_dma(CT[i][j], MT[j], 0, i + 2)
                connect_dma(MT[j], IT[j], 5, 0)       # y

        print(ctx.module)

if __name__ == "__main__":
    flow_arch()
