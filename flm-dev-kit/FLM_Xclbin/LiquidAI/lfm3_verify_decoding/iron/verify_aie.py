# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Thirty-two Q4_0 projection cores across all eight NPU columns for LFM3 verification."""

import numpy as np
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for as core_range
import aie.dialects.aie as aie

from utils import connect_dma, generate_tile_map, lock_acquire, lock_release, mlir_context


def dma_program(block, channels):
    """Each entry is a DMA channel and its circular list of buffer descriptors."""
    index = 0
    for direction, channel, entries in channels:
        count = len(entries)
        with block[index]:
            aie.dma_start(channel_dir=direction, channel=channel,
                          dest=block[index + 1], chain=block[index + 1 + count])
        for i, (buf, acquire, release, offset, length) in enumerate(entries):
            with block[index + 1 + i]:
                lock_acquire(acquire, 1)
                aie.dma_bd(buf, offset=offset, transfer_len=length)
                lock_release(release, 1)
                aie.next_bd(block[index + 1 + (i + 1) % count])
        index += 1 + count
    with block[index]:
        aie.EndOp()


def ring(bufs, acquire, release, size, offset=0):
    return [(buf, acquire, release, offset, size) for buf in bufs]


S2MM = aie.DMAChannelDir.S2MM
MM2S = aie.DMAChannelDir.MM2S
X_WORDS = 8 * 256
W_WORDS = 5120 // 2
Y_WORDS = 8 * 32


def projection_tile(tile, ctx):
    ct, row, col = tile.tile, tile.row, tile.col
    # The old fork read this address as a hint and placed the buffer 64 bytes higher,
    # at 61504. Upstream mlir-aie honours an explicit address EXACTLY, so ask for the
    # address the buffer has to END UP at. 61504 is what rtp_expected/verify_LFM3_1_7B.txt
    # records and what the engine writes: FLM_DLL/detail/lfm3_npu/verify/lfm3_verify.cpp:38
    # constexpr uint32_t kProjectionShape = 61504, written at :285-286 on all 32 cores.
    shape = aie.buffer(ct, ctx.rtp, name=f"RTP_PROJ_SHAPE_{row}_{col}", address=61504, use_write_rtp=True)
    x = [aie.buffer(ct, ctx.x, name=f"px_{row}_{col}_{i}") for i in range(2)]
    w = [aie.buffer(ct, ctx.w, name=f"pw_{row}_{col}_{i}") for i in range(2)]
    y = [aie.buffer(ct, ctx.y, name=f"py_{row}_{col}_{i}") for i in range(2)]
    xp, xc, wp, wc, yp, yc = [aie.lock(ct, lock_id=i, init=2 if i in (0, 2, 4) else 0) for i in range(6)]
    aie.lock(ct, lock_id=6, init=0)

    @aie.core(ct, stack_size=4096)
    def core():
        for _ in core_range(0xFFFFFFFF):
            ctx.proj_l8(*y, *w, *x, shape)

    @aie.mem(ct)
    def memory(block):
        dma_program(block, [
            (S2MM, 0, ring(x, xp, xc, X_WORDS)),
            (S2MM, 1, ring(w, wp, wc, W_WORDS)),
            (MM2S, 0, ring(y, yc, yp, Y_WORDS)),
        ])


def column_memtile(tile, ctx):
    mt, col = tile.tile, tile.col
    x = [aie.buffer(mt, ctx.x, name=f"mx_{col}_{i}") for i in range(2)]
    w = [aie.buffer(mt, ctx.weight_quad, name=f"mw_{col}_{i}") for i in range(2)]
    y = [aie.buffer(mt, ctx.output_quad, name=f"my_{col}_{i}") for i in range(2)]
    xp, xc = aie.lock(mt, lock_id=0, init=2), aie.lock(mt, lock_id=1, init=0)
    wp = aie.lock(mt, lock_id=2, init=2)
    wc = [aie.lock(mt, lock_id=3 + i, init=0) for i in range(4)]
    yp = [aie.lock(mt, lock_id=7 + i, init=2 if i == 0 else 0) for i in range(4)]
    yc = aie.lock(mt, lock_id=11, init=0)

    @aie.memtile_dma(mt)
    def memory(block):
        channels = [
            (S2MM, 0, ring(x, xp, xc, X_WORDS)),
            (MM2S, 0, ring(x, xc, xp, X_WORDS)),
            (S2MM, 1, ring(w, wp, wc[0], 4 * W_WORDS)),
        ]
        for row in range(4):
            channels.append((MM2S, 1 + row, ring(w, wc[row], wc[row + 1] if row < 3 else wp, W_WORDS, row * W_WORDS)))
        for row in range(4):
            channels.append((S2MM, 2 + row, ring(y, yp[row], yp[row + 1] if row < 3 else yc, Y_WORDS, row * Y_WORDS)))
        channels.append((MM2S, 5, ring(y, yc, yp[0], 4 * Y_WORDS)))
        dma_program(block, channels)


def main():
    with mlir_mod_ctx() as module:
        @aie.device(aie.AIEDevice.npu2)
        def device():
            it, mt, ct = generate_tile_map(6, 8)
            ctx = mlir_context()
            dtype = np.dtype[bfloat16]
            x = ctx.data_ty("x", (X_WORDS,), dtype)
            w = ctx.data_ty("w", (W_WORDS,), dtype)
            y = ctx.data_ty("y", (Y_WORDS,), dtype)
            rtp = ctx.data_ty("rtp", (16,), np.dtype[np.int32])
            ctx.data_ty("weight_quad", (4 * W_WORDS,), dtype)
            ctx.data_ty("output_quad", (4 * Y_WORDS,), dtype)
            # Upstream mlir-aie names the object file on the external_func, not the core.
            ctx.func("proj_l8", [y, y, w, w, x, x, rtp], link_with = "proj_l8.o")
            # All 32 compute tiles (8 cols x 4 rows) run native BF16 mmul without weight repacking.
            for col in range(8):
                column_memtile(mt[col], ctx)
                connect_dma(it[3], mt[col], 0, 0)
                connect_dma(it[col], mt[col], 1, 1)
                connect_dma(mt[col], it[col], 5, 0)
                for row in range(4):
                    core = ct[row][col]
                    projection_tile(core, ctx)
                    connect_dma(mt[col], core, 0, 0)
                    connect_dma(mt[col], core, 1 + row, 1)
                    connect_dma(core, mt[col], 0, 2 + row)
        print(module.module)


if __name__ == "__main__":
    main()
