# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_
from utils import mlir_context, tile_with_location, lock_acquire, lock_release

BLK_WORDS = 1024           # a DMA buffer: 4 KB
PARAM_WORDS = 3 * 1024     # the mel filterbank: 3 blocks
SCRATCH_WORDS = 1024


def melfe_cu(tile: tile_with_location, mctx: mlir_context):
    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    melfe = mctx.melfe
    rtp = mctx.buffers[f"rtp_melfe_{ct_row}_{ct_col}"]

    def pair(name):
        return [aie.buffer(tile = ct, datatype = mctx.blk_ty, name = f"{name}_{k}_{ct_row}_{ct_col}") for k in range(2)]

    a_buffers, b_buffers, x_buffers, n_buffers = pair("a"), pair("b"), pair("x"), pair("n")
    params_buffer = aie.buffer(tile = ct, datatype = mctx.params_ty, name = f"params_{ct_row}_{ct_col}")
    scratch_buffer = aie.buffer(tile = ct, datatype = mctx.scratch_ty, name = f"scratch_{ct_row}_{ct_col}")

    a_prod = aie.lock(ct, lock_id = 0, init = 2)
    a_cons = aie.lock(ct, lock_id = 1, init = 0)
    b_prod = aie.lock(ct, lock_id = 2, init = 2)
    b_cons = aie.lock(ct, lock_id = 3, init = 0)
    x_prod = aie.lock(ct, lock_id = 4, init = 2)
    x_cons = aie.lock(ct, lock_id = 5, init = 0)
    n_prod = aie.lock(ct, lock_id = 6, init = 2)
    n_cons = aie.lock(ct, lock_id = 7, init = 0)
    aie.lock(ct, lock_id = 8, init = 0)   # rtp sync: the host sets it to 1 once the call's RTPs are written

    @aie.core(ct, link_with = "melfe.o", stack_size = 1024*8)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            melfe(a_buffers[0], a_buffers[1], b_buffers[0], b_buffers[1], x_buffers[0], x_buffers[1], n_buffers[0], n_buffers[1],
                  params_buffer, scratch_buffer, rtp)

    @aie.mem(ct)
    def mem_body(block):
        # block[1 + 3 c], block[2 + 3 c]: channel c's ping / pong BDs; block[3 + 3 c]: the next channel's dma_start
        S2MM, MM2S = aie.DMAChannelDir.S2MM, aie.DMAChannelDir.MM2S
        chans = [(S2MM, 0, a_buffers, a_prod, a_cons), (S2MM, 1, b_buffers, b_prod, b_cons),
                 (MM2S, 0, x_buffers, x_cons, x_prod), (MM2S, 1, n_buffers, n_cons, n_prod)]
        aie.dma_start(channel_dir = chans[0][0], channel_index = chans[0][1], dest = block[1], chain = block[3])
        for c, (direction, index, bufs, take, give) in enumerate(chans):
            base = 3 * c
            if c > 0:
                with block[base]:
                    aie.dma_start(channel_dir = direction, channel_index = index, dest = block[base + 1], chain = block[base + 3])
            for k in range(2):
                with block[base + 1 + k]:
                    lock_acquire(take, 1)
                    aie.dma_bd(bufs[k])
                    lock_release(give, 1)
                    aie.next_bd(block[base + 2 - k])
        with block[3 * len(chans)]:
            aie.EndOp()
