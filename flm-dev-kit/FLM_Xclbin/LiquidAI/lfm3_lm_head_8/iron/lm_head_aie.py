# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for as range_

from utils import connect_dma, generate_tile_map, lock_acquire, lock_release, mlir_context, tile_with_location


def lm_head_memtile(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row, mt_col = tile.row, tile.col
    w_block = mctx.W_BLOCK_SIZE
    y_elems = mctx.Y_ELEMS

    x_buf = aie.buffer(tile=mt, datatype=mctx.x_ty, name=f"x_{mt_row}_{mt_col}")
    w_buf = [aie.buffer(tile=mt, datatype=mctx.w_mem_ty, name=f"w_{i}_{mt_row}_{mt_col}") for i in range(2)]
    y_buf = [aie.buffer(tile=mt, datatype=mctx.y_mem_ty, name=f"y_{i}_{mt_row}_{mt_col}") for i in range(2)]

    x_prod = aie.lock(mt, lock_id=0, init=1)
    x_cons = aie.lock(mt, lock_id=1, init=0)
    w_prod = aie.lock(mt, lock_id=2, init=2)
    w_cons = [aie.lock(mt, lock_id=3 + i, init=0) for i in range(4)]
    y_prod = [aie.lock(mt, lock_id=7 + i, init=2 if i == 0 else 0) for i in range(4)]
    y_cons = aie.lock(mt, lock_id=11, init=0)

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        # Broadcast x to all 4 compute tiles in the column.
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel=0, dest=block[1], chain=block[2])
        with block[1]:
            lock_acquire(x_prod, 1)
            aie.dma_bd(x_buf)
            lock_release(x_cons, 1)
            aie.next_bd(block[1])
        with block[2]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel=0, dest=block[3], chain=block[4])
        with block[3]:
            lock_acquire(x_cons, 1)
            aie.dma_bd(x_buf)
            lock_release(x_prod, 1)
            aie.next_bd(block[3])

        # Stream 4 Q4_1 weight blocks per K-block from shim (S2MM ch1) and fan out to rows 0..3 (MM2S ch1..4).
        with block[4]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel=1, dest=block[5], chain=block[7])
        for p in range(2):
            with block[5 + p]:
                lock_acquire(w_prod, 1)
                aie.dma_bd(w_buf[p])
                lock_release(w_cons[0], 1)
                aie.next_bd(block[5 + (1 - p)])
        for row in range(4):
            base = 7 + row * 3
            with block[base]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel=1 + row, dest=block[base + 1], chain=block[base + 3])
            for p in range(2):
                with block[base + 1 + p]:
                    lock_acquire(w_cons[row], 1)
                    aie.dma_bd(w_buf[p], offset=w_block * row, transfer_len=w_block)
                    lock_release(w_cons[row + 1] if row < 3 else w_prod, 1)
                    aie.next_bd(block[base + 1 + (1 - p)])

        # Gather 4 compute tile outputs (S2MM ch2..5) into one contiguous column chunk and drain to shim (MM2S ch5).
        for row in range(4):
            base = 19 + row * 3
            with block[base]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel=2 + row, dest=block[base + 1], chain=block[base + 3])
            for p in range(2):
                with block[base + 1 + p]:
                    lock_acquire(y_prod[row], 1)
                    aie.dma_bd(y_buf[p], offset=y_elems * row, transfer_len=y_elems)
                    lock_release(y_prod[row + 1] if row < 3 else y_cons, 1)
                    aie.next_bd(block[base + 1 + (1 - p)])
        with block[31]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel=5, dest=block[32], chain=block[34])
        for p in range(2):
            with block[32 + p]:
                lock_acquire(y_cons, 1)
                aie.dma_bd(y_buf[p])
                lock_release(y_prod[0], 1)
                aie.next_bd(block[32 + (1 - p)])
        with block[34]:
            aie.EndOp()


def lm_head_tile(tile: tile_with_location, mctx: mlir_context):

    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    qmm = mctx.qmm
    x_ty = mctx.x_ty
    w_ty = mctx.w_ty
    y_ty = mctx.y_ty

    x_buffer   = aie.buffer(tile = ct, datatype = x_ty, name = f"x_{ct_row}_{ct_col}")
    w_buffer_0 = aie.buffer(tile = ct, datatype = w_ty, name = f"w_0_{ct_row}_{ct_col}")
    w_buffer_1 = aie.buffer(tile = ct, datatype = w_ty, name = f"w_1_{ct_row}_{ct_col}")
    y_buffer_0 = aie.buffer(tile = ct, datatype = y_ty, name = f"y_0_{ct_row}_{ct_col}")
    y_buffer_1 = aie.buffer(tile = ct, datatype = y_ty, name = f"y_1_{ct_row}_{ct_col}")
    args = [y_buffer_0, y_buffer_1, w_buffer_0, w_buffer_1, x_buffer]

    x_prod_lock = aie.lock(ct, lock_id = 0, init = 1)
    x_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    w_prod_lock = aie.lock(ct, lock_id = 2, init = 2)
    w_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    y_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    y_cons_lock = aie.lock(ct, lock_id = 5, init = 0)

    # Upstream mlir-aie: link_with moved from aie.core() to external_func().
    @aie.core(ct, stack_size = 1024 * 4)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            qmm(*args)

    @aie.mem(ct)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(x_prod_lock, 1)
            aie.dma_bd(x_buffer)
            lock_release(x_cons_lock, 1)
            aie.next_bd(block[1])

        with block[3]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[6])

        with block[4]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer_0)
            lock_release(w_cons_lock, 1)
            aie.next_bd(block[5])

        with block[5]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer_1)
            lock_release(w_cons_lock, 1)
            aie.next_bd(block[4])

        with block[6]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[7], chain=block[9])

        with block[7]:
            lock_acquire(y_cons_lock, 1)
            aie.dma_bd(y_buffer_0)
            lock_release(y_prod_lock, 1)
            aie.next_bd(block[8])

        with block[8]:
            lock_acquire(y_cons_lock, 1)
            aie.dma_bd(y_buffer_1)
            lock_release(y_prod_lock, 1)
            aie.next_bd(block[7])

        with block[9]:
            aie.EndOp()


def main():
    cols, rows = 8, 4
    hidden, tokens, block_rows = 2048, 8, 32
    block_words = 5120 // 2
    dtype = np.dtype[bfloat16]
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            it, mt, ct = generate_tile_map(rows + 2, cols)
            mctx = mlir_context()
            x = mctx.data_ty("x_ty", (hidden * (tokens + 1), 1), dtype)
            w = mctx.data_ty("w_ty", (block_words, 1), dtype)
            y = mctx.data_ty("y_ty", (tokens * block_rows, 1), dtype)
            mctx.data_ty("w_mem_ty", (rows * block_words, 1), dtype)
            mctx.data_ty("y_mem_ty", (rows * tokens * block_rows, 1), dtype)
            mctx.parameter("W_BLOCK_SIZE", block_words)
            mctx.parameter("Q4NX_ROW_BLOCK_SIZE", block_rows)
            mctx.parameter("Y_ELEMS", tokens * block_rows)
            mctx.func("qmm", [y, y, w, w, x], link_with = "qmm.o")

            for col in range(cols):
                lm_head_memtile(mt[col], mctx)
                connect_dma(it[0], mt[col], 0, 0)
                connect_dma(it[col], mt[col], 1, 1)
                for row in range(rows):
                    core = ct[row][col]
                    lm_head_tile(core, mctx)
                    connect_dma(mt[col], core, 0, 0)
                    connect_dma(mt[col], core, row + 1, 1)
                    connect_dma(core, mt[col], 0, row + 2)
                connect_dma(mt[col], it[col], 5, 0)
        print(ctx.module)


if __name__ == "__main__":
    main()
