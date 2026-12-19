# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_
from utils import mlir_context, tile_with_location, lock_acquire, lock_release

CH = 64                    # channels per core
X_PX = 32                  # pixels of an input row (the depthwise mode)
O_PX = 16                  # pixels of an output unit
BLOCK = 192                # bf16 values of a broadcast block
RING = 3 * 66 * CH         # three input rows of the depthwise conv, 64 pixels and a zero pixel on each side
PARAMS = 27 * BLOCK        # the stem mode's parameters: 2 x (9 taps + bias) x 256, in whole blocks
MEL = 3 * 192              # three mel rows


def subsample_cu(tile: tile_with_location, mctx: mlir_context):
    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    subsample = mctx.subsample
    rtp = mctx.buffers[f"rtp_subsample_{ct_row}_{ct_col}"]

    x_buffers = [aie.buffer(tile = ct, datatype = mctx.x_in_ty, name = f"x_{k}_{ct_row}_{ct_col}") for k in range(2)]
    o_buffers = [aie.buffer(tile = ct, datatype = mctx.o_ty, name = f"o_{k}_{ct_row}_{ct_col}") for k in range(2)]
    b_buffer = aie.buffer(tile = ct, datatype = mctx.b_ty, name = f"b_{ct_row}_{ct_col}")
    ring_buffer = aie.buffer(tile = ct, datatype = mctx.ring_ty, name = f"ring_{ct_row}_{ct_col}")
    params_buffer = aie.buffer(tile = ct, datatype = mctx.params_ty, name = f"params_{ct_row}_{ct_col}")
    mel_buffer = aie.buffer(tile = ct, datatype = mctx.mel_ty, name = f"mel_{ct_row}_{ct_col}")

    x_prod_lock = aie.lock(ct, lock_id = 0, init = 2)
    x_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    b_prod_lock = aie.lock(ct, lock_id = 2, init = 1)
    b_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    o_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    o_cons_lock = aie.lock(ct, lock_id = 5, init = 0)
    aie.lock(ct, lock_id = 6, init = 0)   # rtp sync: the host sets it to 1 once the call's RTPs are written

    @aie.core(ct, stack_size = 1024*8)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            subsample(o_buffers[0], o_buffers[1], x_buffers[0], x_buffers[1], b_buffer, ring_buffer, params_buffer, mel_buffer, rtp, ct_row - 2)

    @aie.mem(ct)
    def mem_body(block):
        aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])
        for k in range(2):
            with block[1 + k]:
                lock_acquire(x_prod_lock, 1)
                aie.dma_bd(x_buffers[k])
                lock_release(x_cons_lock, 1)
                aie.next_bd(block[2 - k])

        with block[3]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[5])
        with block[4]:
            lock_acquire(b_prod_lock, 1)
            aie.dma_bd(b_buffer)
            lock_release(b_cons_lock, 1)
            aie.next_bd(block[4])

        with block[5]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[6], chain=block[8])
        for k in range(2):
            with block[6 + k]:
                lock_acquire(o_cons_lock, 1)
                aie.dma_bd(o_buffers[k])
                lock_release(o_prod_lock, 1)
                aie.next_bd(block[7 - k])

        with block[8]:
            aie.EndOp()


def subsample_memtile(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    x_buffers = [aie.buffer(tile = mt, datatype = mctx.x_mem_ty, name = f"x_{k}_{mt_row}_{mt_col}") for k in range(2)]
    b_buffer = aie.buffer(tile = mt, datatype = mctx.b_ty, name = f"b_{mt_row}_{mt_col}")
    o_buffers = [aie.buffer(tile = mt, datatype = mctx.o_mem_ty, name = f"o_{k}_{mt_row}_{mt_col}") for k in range(2)]

    x_prod_lock = aie.lock(mt, lock_id = 0, init = 2)
    # x_cons[i]: the row is in, core i's channels may leave; the four cores are served one after the other
    x_cons = [aie.lock(mt, lock_id = 1 + i, init = 0) for i in range(4)]
    b_prod_lock = aie.lock(mt, lock_id = 5, init = 1)
    b_cons_lock = aie.lock(mt, lock_id = 6, init = 0)
    # o_prod[i]: core i's channels of the output unit may land; then the unit leaves
    o_prod = [aie.lock(mt, lock_id = 7 + i, init = 2 if i == 0 else 0) for i in range(4)]
    o_cons_lock = aie.lock(mt, lock_id = 11, init = 0)

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        b = 0

        def start(direction, ch, n_bds):
            # this channel's BDs are block[b + 1 .. b + n_bds]; the next dma_start sits in block[b + n_bds + 1]
            nonlocal b
            aie.dma_start(channel_dir = direction, channel = ch, dest = block[b + 1], chain = block[b + n_bds + 1])
            first = b + 1
            b += n_bds + 1
            return first

        S2MM, MM2S = aie.DMAChannelDir.S2MM, aie.DMAChannelDir.MM2S

        f = start(S2MM, 0, 2)                       # x row in
        for k in range(2):
            with block[f + k]:
                lock_acquire(x_prod_lock, 1)
                aie.dma_bd(x_buffers[k])
                lock_release(x_cons[0], 1)
                aie.next_bd(block[f + 1 - k])

        for i in range(4):                          # core i: its CH channels of every pixel
            with block[b]:
                f = start(MM2S, i, 2)
            for k in range(2):
                with block[f + k]:
                    lock_acquire(x_cons[i], 1)
                    aie.dma_bd(x_buffers[k], offset = i * CH, transfer_len = X_PX * CH, sizes = [dim[0] for dim in [(X_PX, 4 * CH), (CH, 1)]], strides = [dim[1] for dim in [(X_PX, 4 * CH), (CH, 1)]])
                    lock_release(x_cons[i + 1] if i < 3 else x_prod_lock, 1)
                    aie.next_bd(block[f + 1 - k])

        with block[b]:
            f = start(S2MM, 1, 1)                   # a broadcast block in
        with block[f]:
            lock_acquire(b_prod_lock, 1)
            aie.dma_bd(b_buffer)
            lock_release(b_cons_lock, 1)
            aie.next_bd(block[f])

        with block[b]:
            f = start(MM2S, 4, 1)                   # ... and on to the 4 cores
        with block[f]:
            lock_acquire(b_cons_lock, 1)
            aie.dma_bd(b_buffer)
            lock_release(b_prod_lock, 1)
            aie.next_bd(block[f])

        for i in range(4):                          # core i's channels of the output unit
            with block[b]:
                f = start(S2MM, 2 + i, 2)
            for k in range(2):
                with block[f + k]:
                    lock_acquire(o_prod[i], 1)
                    aie.dma_bd(o_buffers[k], offset = i * CH, transfer_len = O_PX * CH, sizes = [dim[0] for dim in [(O_PX, 4 * CH), (CH, 1)]], strides = [dim[1] for dim in [(O_PX, 4 * CH), (CH, 1)]])
                    lock_release(o_prod[i + 1] if i < 3 else o_cons_lock, 1)
                    aie.next_bd(block[f + 1 - k])

        with block[b]:
            f = start(MM2S, 5, 2)                   # output unit out
        for k in range(2):
            with block[f + k]:
                lock_acquire(o_cons_lock, 1)
                aie.dma_bd(o_buffers[k], offset = 0, transfer_len = O_PX * 4 * CH)
                lock_release(o_prod[0], 1)
                aie.next_bd(block[f + 1 - k])

        with block[b]:
            aie.EndOp()
