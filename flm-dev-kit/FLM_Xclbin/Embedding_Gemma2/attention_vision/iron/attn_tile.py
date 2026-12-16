# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
try:
    from aie.helpers.dialects.ext.scf import _for as range_
except ImportError:
    from aie.helpers.dialects.scf import _for as range_
from typing import List
from aie.ir import StringAttr
from utils import mlir_context, tile_with_location, connect_dma, connect_port, lock_acquire, lock_release, dma_bd_compat, core_link_kwargs

def attn_cttile(tile: tile_with_location, mctx: mlir_context):

    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    attn = mctx.attn
    rtp_buffer = mctx.buffers[f"rtp_attn_core_{ct_row}_{ct_col}"]
    addr = mctx.core_addr
    # the pinned layout needs the basic sequential allocator (the bank-aware one re-places a second pinned buffer in a bank)
    if addr:
        tile_op = ct.owner if hasattr(ct, "owner") else ct.operation
        tile_op.attributes["allocation_scheme"] = StringAttr.get("basic-sequential")

    q_buffer = aie.buffer(tile = ct, datatype = mctx.q_ty, name = f"q_{ct_row}_{ct_col}", address = addr.get("q"))
    a_buffer_0 = aie.buffer(tile = ct, datatype = mctx.piece_ty, name = f"a_0_{ct_row}_{ct_col}", address = addr.get("a_0"))
    a_buffer_1 = aie.buffer(tile = ct, datatype = mctx.piece_ty, name = f"a_1_{ct_row}_{ct_col}", address = addr.get("a_1"))
    b_buffer_0 = aie.buffer(tile = ct, datatype = mctx.piece_ty, name = f"b_0_{ct_row}_{ct_col}", address = addr.get("b_0"))
    b_buffer_1 = aie.buffer(tile = ct, datatype = mctx.piece_ty, name = f"b_1_{ct_row}_{ct_col}", address = addr.get("b_1"))
    o_buffer_0 = aie.buffer(tile = ct, datatype = mctx.o_ty, name = f"o_0_{ct_row}_{ct_col}", address = addr.get("o_0"))
    o_buffer_1 = aie.buffer(tile = ct, datatype = mctx.o_ty, name = f"o_1_{ct_row}_{ct_col}", address = addr.get("o_1"))
    p_buffer = aie.buffer(tile = ct, datatype = mctx.p_ty, name = f"p_{ct_row}_{ct_col}", address = addr.get("p"))
    p2_buffer = aie.buffer(tile = ct, datatype = mctx.p_ty, name = f"p2_{ct_row}_{ct_col}", address = addr.get("p2"))
    m_buffer = aie.buffer(tile = ct, datatype = mctx.m_ty, name = f"m_{ct_row}_{ct_col}", address = addr.get("m"))
    y_buffer = aie.buffer(tile = ct, datatype = mctx.y_ty, name = f"y_{ct_row}_{ct_col}", address = addr.get("y"))
    l_buffer = aie.buffer(tile = ct, datatype = mctx.l_ty, name = f"l_{ct_row}_{ct_col}", address = addr.get("l"))

    a_prod_lock = aie.lock(ct, lock_id = 0, init = 2)
    a_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    b_prod_lock = aie.lock(ct, lock_id = 2, init = 2)
    b_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    o_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    o_cons_lock = aie.lock(ct, lock_id = 5, init = 0)

    @aie.core(ct, **core_link_kwargs("attn.o"), stack_size = 1024*2)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            attn(o_buffer_0, o_buffer_1, q_buffer, a_buffer_0, a_buffer_1, b_buffer_0, b_buffer_1, p_buffer, p2_buffer, m_buffer,
                 y_buffer, l_buffer, rtp_buffer, ct_row - 2, ct_col)

    @aie.mem(ct)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(a_prod_lock, 1)
            dma_bd_compat(a_buffer_0)
            lock_release(a_cons_lock, 1)
            aie.next_bd(block[2])

        with block[2]:
            lock_acquire(a_prod_lock, 1)
            dma_bd_compat(a_buffer_1)
            lock_release(a_cons_lock, 1)
            aie.next_bd(block[1])

        with block[3]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1, dest=block[4], chain=block[6])

        with block[4]:
            lock_acquire(b_prod_lock, 1)
            dma_bd_compat(b_buffer_0)
            lock_release(b_cons_lock, 1)
            aie.next_bd(block[5])

        with block[5]:
            lock_acquire(b_prod_lock, 1)
            dma_bd_compat(b_buffer_1)
            lock_release(b_cons_lock, 1)
            aie.next_bd(block[4])

        with block[6]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest=block[7], chain=block[9])

        with block[7]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_0)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[8])

        with block[8]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_1)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[7])

        with block[9]:
            aie.EndOp()

# Every memtile gathers the o of 4 cores (S2MM 2-5, lq rows each, in 8-row tiles of [dh tile 8][8][8]) into 4 lq rows x 64
# and sends them to its shim (MM2S 5).
# Memtiles 3 and 7 also relay the two input streams of their group: S2MM 0 -> MM2S 0 (port a), S2MM 1 -> MM2S 1 (port b).
def attn_memtile(tile: tile_with_location, mctx: mlir_context, has_input: bool):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    lq = mctx.lq
    d = mctx.d
    slots = mctx.mem_slots

    o_buffers = [aie.buffer(tile = mt, datatype = mctx.o_mem_ty, name = f"o_{k}_{mt_row}_{mt_col}") for k in range(2)]
    # per core c: o_free[c] / o_full[c] guard its lq-row region of each buffer, so the 4 cores drain in parallel
    o_free = [aie.lock(mt, lock_id = c, init = 2) for c in range(4)]
    o_full = [aie.lock(mt, lock_id = 4 + c, init = 0) for c in range(4)]

    rings = []
    if has_input:
        for r in range(2):
            bufs = [aie.buffer(tile = mt, datatype = mctx.mem_piece_ty, name = f"in{r}_{k}_{mt_row}_{mt_col}") for k in range(slots)]
            prod = aie.lock(mt, lock_id = 8 + 2 * r, init = slots)
            cons = aie.lock(mt, lock_id = 9 + 2 * r, init = 0)
            rings.append((bufs, prod, cons))

    o_dims = [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        steps = []
        for r, (bufs, prod, cons) in enumerate(rings):
            steps.append((DMAChannelDir.S2MM, r, [(prod, cons, b, None, None, None) for b in bufs]))
            steps.append((DMAChannelDir.MM2S, r, [(cons, prod, b, None, None, None) for b in bufs]))
        for c in range(4):
            steps.append((DMAChannelDir.S2MM, 2 + c, [(o_free[c], o_full[c], o_buffers[k], c * lq * d, lq * d, o_dims)
                                                       for k in range(2)]))
        # the 4 regions of a buffer are contiguous, so sending them in order is the same stream as the whole buffer
        steps.append((DMAChannelDir.MM2S, 5, [(o_full[c], o_free[c], o_buffers[k], c * lq * d, lq * d, None)
                                              for k in range(2) for c in range(4)]))

        # each channel is a ring of BDs (acquire -> transfer -> release); the next channel starts in its chain block
        first = 1
        chain = None
        for direction, ch, bds in steps:
            nxt = first + len(bds)
            if chain is None:
                aie.dma_start(channel_dir = direction, channel_index = ch, dest = block[first], chain = block[nxt])
            else:
                with block[chain]:
                    aie.dma_start(channel_dir = direction, channel_index = ch, dest = block[first], chain = block[nxt])
            for k, (acq, rel, buf, off, length, dims) in enumerate(bds):
                with block[first + k]:
                    lock_acquire(acq, 1)
                    dma_bd_compat(buf, offset = off, len = length, dimensions = dims)
                    lock_release(rel, 1)
                    aie.next_bd(block[first + (k + 1) % len(bds)])
            chain = nxt
            first = nxt + 1
        with block[chain]:
            aie.EndOp()
