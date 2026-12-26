# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_
from utils import mlir_context, tile_with_location, lock_acquire, lock_release

# the parameter block: 3 rows of 1024 bf16 slots (a norm weight; the QK norm's weights, RoPE rows and nothing; the
# attention's two query rows and the slots' key ranges)
W_ROWS = 3
# bf16 slots of the core's work buffer
WORK = 2048


def dec_rows_cu(tile: tile_with_location, mctx: mlir_context, xs_own, xs_south):
    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    dec_rows = mctx.dec_rows
    rtp = mctx.buffers[f"rtp_dec_rows_{ct_row}_{ct_col}"]

    x_buffer_0 = aie.buffer(tile = ct, datatype = mctx.x_in_ty, name = f"x_0_{ct_row}_{ct_col}")
    x_buffer_1 = aie.buffer(tile = ct, datatype = mctx.x_in_ty, name = f"x_1_{ct_row}_{ct_col}")
    o_buffer_0 = aie.buffer(tile = ct, datatype = mctx.o_ty, name = f"o_0_{ct_row}_{ct_col}")
    o_buffer_1 = aie.buffer(tile = ct, datatype = mctx.o_ty, name = f"o_1_{ct_row}_{ct_col}")
    w_buffer = aie.buffer(tile = ct, datatype = mctx.w_ty, name = f"w_{ct_row}_{ct_col}")
    work_buffer = aie.buffer(tile = ct, datatype = mctx.work_ty, name = f"work_{ct_row}_{ct_col}")

    x_prod_lock = aie.lock(ct, lock_id = 0, init = 2)
    x_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    w_prod_lock = aie.lock(ct, lock_id = 2, init = 1)
    w_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    o_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    o_cons_lock = aie.lock(ct, lock_id = 5, init = 0)
    aie.lock(ct, lock_id = 6, init = 0)   # rtp sync: the host sets it to 1 once the call's RTPs are written
    aie.lock(ct, lock_id = 7, init = 0)   # exchange, up: this core's partial sum is in xs[0] for the core above
    aie.lock(ct, lock_id = 8, init = 0)   # exchange, down: the core above left the column's sum in xs[1]

    @aie.core(ct, stack_size = 1024*8)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            dec_rows(o_buffer_0, o_buffer_1, x_buffer_0, x_buffer_1, work_buffer, w_buffer, rtp, xs_own, xs_south, ct_row - 2)

    @aie.mem(ct)
    def mem_body(block):
        aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(x_prod_lock, 1)
            aie.dma_bd(x_buffer_0)
            lock_release(x_cons_lock, 1)
            aie.next_bd(block[2])

        with block[2]:
            lock_acquire(x_prod_lock, 1)
            aie.dma_bd(x_buffer_1)
            lock_release(x_cons_lock, 1)
            aie.next_bd(block[1])

        with block[3]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[5])

        with block[4]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer)
            lock_release(w_cons_lock, 1)
            aie.next_bd(block[4])

        with block[5]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[6], chain=block[8])

        with block[6]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_0)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[7])

        with block[7]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_1)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[6])

        with block[8]:
            aie.EndOp()


def dec_rows_memtile(tile: tile_with_location, mctx: mlir_context, shared = None):
    """shared = (index, columns): the parameters of all `columns` dec_rows columns arrive on one stream, broadcast to
    their memtiles, as [columns x rows 0, 1][columns x row 2]; this memtile forwards its column's. None: the column has
    its own parameter stream of W_ROWS rows."""
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col
    d = mctx.d

    x_buffers = [aie.buffer(tile = mt, datatype = mctx.x_mem_ty, name = f"x_{k}_{mt_row}_{mt_col}") for k in range(2)]
    w_buffer = aie.buffer(tile = mt, datatype = mctx.w_all_ty if shared else mctx.w_ty, name = f"w_{mt_row}_{mt_col}")
    o_buffers = [aie.buffer(tile = mt, datatype = mctx.o_mem_ty, name = f"o_{k}_{mt_row}_{mt_col}") for k in range(2)]

    x_prod_lock = aie.lock(mt, lock_id = 0, init = 2)
    # x_cons[i]: the row is in, core i's slice may leave; the four slices leave one after the other
    x_cons = [aie.lock(mt, lock_id = 1 + i, init = 0) for i in range(4)]
    w_prod_lock = aie.lock(mt, lock_id = 5, init = 1)
    w_cons_lock = aie.lock(mt, lock_id = 6, init = 0)
    # o_prod[i]: core i's slice of the output row may land; then the row leaves
    o_prod = [aie.lock(mt, lock_id = 7 + i, init = 2 if i == 0 else 0) for i in range(4)]
    o_cons_lock = aie.lock(mt, lock_id = 11, init = 0)
    w_mid_lock = aie.lock(mt, lock_id = 12, init = 0) if shared else None   # between a shared block's two descriptors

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

        for i in range(4):                          # core i: [a_i | b_i], two runs of d channels 4 d apart
            with block[b]:
                f = start(MM2S, i, 2)
            for k in range(2):
                with block[f + k]:
                    lock_acquire(x_cons[i], 1)
                    aie.dma_bd(x_buffers[k], offset = i * d, transfer_len = 2 * d, sizes = [dim[0] for dim in [(2, 4 * d), (d, 1)]], strides = [dim[1] for dim in [(2, 4 * d), (d, 1)]])
                    lock_release(x_cons[i + 1] if i < 3 else x_prod_lock, 1)
                    aie.next_bd(block[f + 1 - k])

        with block[b]:
            f = start(S2MM, 1, 1)                   # parameters in
        with block[f]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer)
            lock_release(w_cons_lock, 1)
            aie.next_bd(block[f])

        if shared:
            index, columns = shared
            row = 4 * d
            with block[b]:
                f = start(MM2S, 4, 2)               # parameters to the 4 cores: the column's rows 0, 1, then its row 2
            with block[f]:
                lock_acquire(w_cons_lock, 1)
                aie.dma_bd(w_buffer, offset = index * 2 * row, transfer_len = 2 * row)
                lock_release(w_mid_lock, 1)
                aie.next_bd(block[f + 1])
            with block[f + 1]:
                lock_acquire(w_mid_lock, 1)
                aie.dma_bd(w_buffer, offset = columns * 2 * row + index * row, transfer_len = row)
                lock_release(w_prod_lock, 1)
                aie.next_bd(block[f])
        else:
            with block[b]:
                f = start(MM2S, 4, 1)               # parameters to the 4 cores
            with block[f]:
                lock_acquire(w_cons_lock, 1)
                aie.dma_bd(w_buffer)
                lock_release(w_prod_lock, 1)
                aie.next_bd(block[f])

        for i in range(4):                          # core i's output slice
            with block[b]:
                f = start(S2MM, 2 + i, 2)
            for k in range(2):
                with block[f + k]:
                    lock_acquire(o_prod[i], 1)
                    aie.dma_bd(o_buffers[k], offset = i * d, transfer_len = d)
                    lock_release(o_prod[i + 1] if i < 3 else o_cons_lock, 1)
                    aie.next_bd(block[f + 1 - k])

        with block[b]:
            f = start(MM2S, 5, 2)                   # output row out
        for k in range(2):
            with block[f + k]:
                lock_acquire(o_cons_lock, 1)
                aie.dma_bd(o_buffers[k], offset = 0, transfer_len = 4 * d)
                lock_release(o_prod[0], 1)
                aie.next_bd(block[f + 1 - k])

        with block[b]:
            aie.EndOp()
