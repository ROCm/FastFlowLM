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
from attn_tile import attn_cttile, attn_memtile

# embedding_gemma2 vision tower: bidirectional attention, 12 heads of 64. A core takes lq query rows of one head per round;
# the 16 cores of columns 4 g .. 4 g + 3 (group g) take 16 lq rows of one head and share the two input streams of memtile
# 4 g + 3: port a (core S2MM 0) carries q then K, port b (S2MM 1) q then V^T, both in pieces of one 64-key block.
def flow_arch(lq):
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d = 64
    kblk = 64
    piece_bytes = kblk * d * 9 // 8
    q_bytes = lq * d * 9 // 8
    mem_slots = 4
    row_tiles = lq // 8

    # core buffer addresses: the data memory is 8 banks of 8 KB, and a bank serves one access a cycle. The DMA-written slots
    # (a_0 a_1 b_0 b_1) keep to their own banks, so x (q, K, m -> p, p2) and P V (p, p2, V^T, y) never read or write a bank the
    # DMA is filling with the next pieces (bar the last KB of p2, which shares b_0's bank); the RTPs stay at 59392 (bank 7),
    # where the host writes them. Each segment is (first byte, end limit, buffers). Shapes that do not fit fall back to the
    # default allocation.
    bank = 8192
    sizes = dict(q = q_bytes, a_0 = piece_bytes, a_1 = piece_bytes, b_0 = piece_bytes, b_1 = piece_bytes,
                 o_0 = 16 * d, o_1 = 16 * d, p = lq * kblk * 9 // 8, p2 = lq * kblk * 9 // 8, m = row_tiles * 128,
                 l = row_tiles * 256, y = lq * d * 4, rtp = 32)
    plan = [(2048, bank, ["a_0", "o_0"]), (bank, 2 * bank, ["a_1", "o_1", "m"]), (2 * bank, 4 * bank, ["y"]),
            (4 * bank, 6 * bank, ["q", "p2", "b_0"]), (6 * bank, 7 * bank, ["b_1"]), (7 * bank, 8 * bank, ["l", "rtp", "p"])]
    core_addr = {}
    fits = True
    for a, end, names in plan:
        for nm in names:
            core_addr[nm] = a
            a = (a + sizes[nm] + 127) // 128 * 128
        fits = fits and a <= end
    fits = fits and core_addr["rtp"] == 59392
    core_addr = core_addr if fits else {}

    bf16_dtype = np.dtype[bfloat16]
    f32_dtype = np.dtype[np.float32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            q_ty = mctx.data_ty('q_ty', (q_bytes // 2,), bf16_dtype)
            piece_ty = mctx.data_ty('piece_ty', (piece_bytes // 2,), bf16_dtype)
            mem_piece_ty = mctx.data_ty('mem_piece_ty', (piece_bytes // 2,), bf16_dtype)

            o_ty = mctx.data_ty('o_ty', (8 * d, ), bf16_dtype)
            o_mem_ty = mctx.data_ty('o_mem_ty', (4 * lq, d), bf16_dtype)
            p_ty = mctx.data_ty('p_ty', (lq * kblk * 9 // 8 // 2,), bf16_dtype)
            m_ty = mctx.data_ty('m_ty', (row_tiles * 64,), bf16_dtype)
            l_ty = mctx.data_ty('l_ty', (row_tiles * 64,), f32_dtype)
            y_ty = mctx.data_ty('y_ty', (lq * d,), f32_dtype)
            rtp_ty = mctx.data_ty('rtp_ty', (8,), np.dtype[np.int32])

            mctx.parameter('lq', lq)
            mctx.parameter('d', d)
            mctx.parameter('mem_slots', mem_slots)
            mctx.parameter('core_addr', core_addr)
            mctx.func("attn", [o_ty, o_ty, q_ty, piece_ty, piece_ty, piece_ty, piece_ty, p_ty, p_ty, m_ty, y_ty, l_ty, rtp_ty,
                               T.i32(), T.i32()])

            attn_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]

            for i in range(total_rows):
                for j in range(total_cols):
                    mctx.buffer(f"rtp_attn_core_{attn_core[i][j].row}_{attn_core[i][j].col}", attn_core[i][j], rtp_ty, use_write_rtp = True,
                                address = core_addr.get("rtp"))

            for j in range(total_cols):
                for i in range(total_rows):
                    attn_cttile(attn_core[i][j], mctx)

            for j in range(total_cols):
                attn_memtile(MT[j], mctx, has_input = (j % 4 == 3))

            # group g: shim 4 g + 3 -> memtile 4 g + 3 -> the 16 cores of columns 4 g .. 4 g + 3, one stream per port
            for g in range(2):
                connect_dma(IT[4 * g + 3], MT[4 * g + 3], 0, 0)
                connect_dma(IT[4 * g + 3], MT[4 * g + 3], 1, 1)
                for c in range(4 * g, 4 * g + 4):
                    for i in range(total_rows):
                        connect_dma(MT[4 * g + 3], attn_core[i][c], 0, 0)
                        connect_dma(MT[4 * g + 3], attn_core[i][c], 1, 1)

            # o_out: memtile 2 j takes rows 0 and 1 of columns 2 j, 2 j + 1, memtile 2 j + 1 rows 2, 3 (4 consecutive members of
            # the group, 4 lq rows of its head)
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
    # argv: MODEL_TYPE, lq (rows per core: 16, 32 or 64)
    flow_arch(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
