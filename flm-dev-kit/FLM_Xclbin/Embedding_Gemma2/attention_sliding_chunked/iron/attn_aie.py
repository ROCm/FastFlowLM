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

# embedding_gemma2 sliding layers: bidirectional sliding-window attention, 4 q heads over 2 kv heads of 256. A core
# takes 32 query rows of one head per round (a round is 256 positions x 4 heads). The 16 cores of columns 4 j .. 4 j + 3 (q heads
# 2 j, 2 j + 1, kv head j) share the two input streams of memtile 4 j + 3, both in 2304-byte pieces: port a (core S2MM 0) carries
# the q of head 2 j then the first dh half of each K tile and V^T block, port b (S2MM 1) the q of head 2 j + 1 then the second halves.
def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d = 256
    lq = 16
    lk = 16
    lq_ct = 32
    lk_block = 128
    piece_bytes = 2304
    mem_piece_bytes = 8 * piece_bytes   # one memtile buffer: 8 pieces (a whole K block half, or 8 V^T halves)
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

            # o leaves a core one bfp16 8 x 8 tile (72 B) at a time; the buffer stays 128 B so the core layout (and the
            # RTP addresses) do not move
            o_ty = mctx.data_ty('o_ty', (64, ), bf16_dtype)
            o_mem_ty = mctx.data_ty('o_mem_ty', (lq_ct * 4 * d * 9 // 8 // 2,), bf16_dtype)
            s_ty = mctx.data_ty('s_ty', (lq_ct, lk_block), bf16_dtype)
            m_ty = mctx.data_ty('m_ty', (lq_ct, lk), bf16_dtype)
            y_ty = mctx.data_ty('y_ty', (lq_ct, d), y_dtype)
            L_ty = mctx.data_ty('L_ty', (8,), np.dtype[np.int32])

            mctx.parameter('lq_ct', lq_ct)
            mctx.parameter('d', d)
            mctx.parameter('mem_slots', mem_slots)
            mctx.func("attn", [o_ty, o_ty, q_ty, piece_ty, piece_ty, piece_ty, piece_ty, s_ty, m_ty, y_ty, L_ty, L_ty, L_ty,
                               T.i32(), T.i32()])

            attn_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]

            # The engine writes these three RTPs at fixed addresses:
            # FLM_DLL/detail/embedding_gemma2_npu/eg2_swa.hpp:33
            # (L_VALID_ADDR, Q_CHUNKS_ADDR, WINDOW_ADDR), matching this
            # artifact's rtp_addresses.lock.txt stanza. Upstream mlir-aie's
            # allocator places them elsewhere, so pin them.
            l_begin_rtp_address = 63744
            l_chunks_rtp_address = 63776
            window_size_rtp_address = 63808

            for i in range(total_rows):
                for j in range(total_cols):
                    mctx.buffer(f"L_begin_attn_core_{attn_core[i][j].row}_{attn_core[i][j].col}", attn_core[i][j], L_ty, use_write_rtp = True, address = l_begin_rtp_address)
                    mctx.buffer(f"L_chunks_attn_core_{attn_core[i][j].row}_{attn_core[i][j].col}", attn_core[i][j], L_ty, use_write_rtp = True, address = l_chunks_rtp_address)
                    mctx.buffer(f"window_size_attn_core_{attn_core[i][j].row}_{attn_core[i][j].col}", attn_core[i][j], L_ty, use_write_rtp = True, address = window_size_rtp_address)

            for j in range(total_cols):
                for i in range(total_rows):
                    attn_cttile(attn_core[i][j], mctx)

            for j in range(total_cols):
                attn_memtile(MT[j], mctx, has_input = (j % 4 == 3))

            # kv head j: shim 4 j + 3 -> memtile 4 j + 3 -> the 16 cores of columns 4 j .. 4 j + 3, one stream per port
            for j in range(2):
                connect_dma(IT[4 * j + 3], MT[4 * j + 3], 0, 0)
                connect_dma(IT[4 * j + 3], MT[4 * j + 3], 1, 1)
                for c in range(4 * j, 4 * j + 4):
                    for i in range(total_rows):
                        connect_dma(MT[4 * j + 3], attn_core[i][c], 0, 0)
                        connect_dma(MT[4 * j + 3], attn_core[i][c], 1, 1)

            # o_out: memtile 2 j takes rows 0 and 1 of columns 2 j, 2 j + 1 (128 positions of head j), memtile 2 j + 1 rows 2, 3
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
