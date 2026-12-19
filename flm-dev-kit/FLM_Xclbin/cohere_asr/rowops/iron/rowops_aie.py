# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Cohere Transcribe 2 Nano row operations between the matrix products (kernel/rowops.cc): the conv module core, the
# SwiGLU / GLU / SiLU gates, the per-head QK RMSNorm with RoPE, the residual add with RMSNorm.
# Dataflow of Gemma4/conv1d_prefill: a column takes a segment of rows, its four cores 192 of the 768 channels each.
#   x: shim c MM2S0 -> memtile S2MM0 (one row [a | b] of 2 x 768, ping / pong) -> MM2S0..3 -> core S2MM0 ([a_i | b_i], 2 x 192)
#   w: shim c MM2S1 -> memtile S2MM1 -> MM2S4, broadcast to the 4 cores' S2MM1 (the whole parameter block)
#   y: core MM2S0 -> memtile S2MM2..5 (192 each, one row of 768) -> MM2S5 -> shim c S2MM0
# The cores of a column also pass one float per row up and down the column (the RMSNorm's sum of squares over all 768
# channels): each core has a two-float exchange buffer that the core above it reads and writes too.

import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
from aie.dialects import memref

from utils import connect_dma, generate_tile_map, mlir_context
from rowops_tile import rowops_cu, rowops_memtile, W_ROWS, WORK


def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d = 192   # channels per core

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
            mctx.func("rowops", [o_ty, o_ty, x_in_ty, x_in_ty, work_ty, w_ty, rtp_ty, xs_ty, xs_ty, T.i32()], link_with = "rowops.o")

            for j in range(total_cols):
                memref.global_(f"x_{j}", T.memref(1 * d * 8, T.bf16()), sym_visibility = "public")
                memref.global_(f"w_{j}", T.memref(W_ROWS * d * 4, T.bf16()), sym_visibility = "public")
                memref.global_(f"o_{j}", T.memref(1 * d * 4, T.bf16()), sym_visibility = "public")

            # The engine writes this RTP at a fixed address: package_rtp() in
            # FLM_DLL/detail/cohere_asr_npu/npu/cohere_asr_chain.cpp ("rowops", 35456),
            # also locked in rtp_addresses.lock.txt. Upstream mlir-aie has no
            # --alloc-scheme=basic-sequential, so pin it explicitly.
            rtp_address = 35456
            for i in range(total_rows):
                for j in range(total_cols):
                    mctx.buffer(f"rtp_rowops_{CT[i][j].row}_{CT[i][j].col}", CT[i][j], rtp_ty, use_write_rtp = True, address = rtp_address)

            for j in range(total_cols):
                xs = [aie.buffer(tile = CT[i][j].tile, datatype = xs_ty, name = f"xs_{CT[i][j].row}_{CT[i][j].col}") for i in range(total_rows)]
                for i in range(total_rows):
                    rowops_cu(CT[i][j], mctx, xs[i], xs[max(i - 1, 0)])
                rowops_memtile(MT[j], mctx)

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
