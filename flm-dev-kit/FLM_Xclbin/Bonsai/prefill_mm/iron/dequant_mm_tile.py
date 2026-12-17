# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
from aie.ir import IntegerAttr, IntegerType
import os
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
try:  # mlir-aie as pinned by CI
    from aie.helpers.dialects.ext.scf import _for as range_
except ImportError:  # newer mlir-aie moved it
    from aie.helpers.dialects.scf import _for as range_
from typing import List
from utils import core_link_kwargs, dma_bd_compat, mlir_context, tile_with_location, connect_dma, connect_port, lock_acquire, lock_release, ENABLE_CHESSCC

SPLIT = os.environ.get("Q1_SPLIT", "0") == "1"
W7 = SPLIT and os.environ.get("Q1_W7", "0") == "1"


def dequant_mm_tile(tile_e: tile_with_location, tile_o: tile_with_location, mctx: mlir_context):

    ct_e = tile_e.tile
    ct_e_row = tile_e.row
    ct_e_col = tile_e.col
    ct_o = tile_o.tile
    ct_o_row = tile_o.row
    ct_o_col = tile_o.col


    x_ty = mctx.x_ty
    qw_ty = mctx.qw_ty
    w_ty = mctx.w_ty
    y_ty = mctx.y_ty
    y_acc_ty = mctx.y_acc_ty

    dequant_mm_e = mctx.dequant_mm_e
    dequant_mm_o = mctx.dequant_mm_o

    m_slice = mctx.m_slice
    k_slice = mctx.k_slice

    if SPLIT:
        pin_e, pin_o = (_pinned_even_buffers_w7, _pinned_odd_buffers_w7) if W7 else (_pinned_even_buffers_split, _pinned_odd_buffers_split)
        (x_buffer_e_0, x_buffer_e_1, qw_buffer_0, qw_buffer_1, y_buffer_e_0, y_buffer_e_1, y_acc_buffer_e, w_e3, w_e1) = \
            pin_e(mctx, ct_e, ct_e_row, ct_e_col)
        (w_o3, w_o1, x_buffer_o_0, x_buffer_o_1, y_buffer_o_0, y_buffer_o_1, y_acc_buffer_o) = \
            pin_o(mctx, ct_o, ct_o_row, ct_o_col)
        w_args = [w_e3, w_e1, w_o3, w_o1]
    else:
        (x_buffer_e_0, x_buffer_e_1, qw_buffer_0, qw_buffer_1, y_buffer_e_0, y_buffer_e_1, y_acc_buffer_e, w_buffer_s0, t_buffer_e) = \
            _pinned_even_buffers(mctx, ct_e, ct_e_row, ct_e_col, x_ty, qw_ty, y_ty, y_acc_ty, w_ty)
    K_div_k_buffer_e = mctx.buffers[f"K_div_k_{ct_e_row}_{ct_e_col}"]
    rtp_activate_e = mctx.buffers[f"rtp_act_{ct_e_row}_{ct_e_col}"]

    if not SPLIT:
        w_buffer_s1, x_buffer_o_0, x_buffer_o_1, y_buffer_o_0, y_buffer_o_1, y_acc_buffer_o, t_buffer_o = \
            _pinned_odd_buffers(mctx, ct_o, ct_o_row, ct_o_col, w_ty, x_ty, y_ty, y_acc_ty)
    K_div_k_buffer_o = mctx.buffers[f"K_div_k_{ct_o_row}_{ct_o_col}"]
    rtp_activate_o = mctx.buffers[f"rtp_act_{ct_o_row}_{ct_o_col}"]
    
    x_prod_lock = aie.lock(ct_e, lock_id = 0, init = 2)
    x_cons_lock = aie.lock(ct_e, lock_id = 1, init = 0)
    qw_prod_lock = aie.lock(ct_e, lock_id = 2, init = 4)
    qw_cons_lock = aie.lock(ct_e, lock_id = 3, init = 0)
    y_prod_lock = aie.lock(ct_e, lock_id = 4, init = 2)
    y_cons_lock = aie.lock(ct_e, lock_id = 5, init = 0)
    sync_lock = aie.lock(ct_e, lock_id = 6, init = 0)
    x_prod_lock_o = aie.lock(ct_o, lock_id = 0, init = 2)
    x_cons_lock_o = aie.lock(ct_o, lock_id = 1, init = 0)
    y_prod_lock_o = aie.lock(ct_o, lock_id = 4, init = 2)
    y_cons_lock_o = aie.lock(ct_o, lock_id = 5, init = 0)
    # Second half of the w_buffer rendezvous.  One lock only gives a one-way
    # signal; the shared buffer needs a real barrier in both directions, both
    # after the two dequant halves and after both cores have read the tile.
    sync_lock_o = aie.lock(ct_o, lock_id = 6, init = 0)
    
    @aie.core(ct_e, stack_size = 1024 * 4, **core_link_kwargs("dequant_mm_e.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            if SPLIT:
                dequant_mm_e(y_buffer_e_0, y_buffer_e_1, x_buffer_e_0, x_buffer_e_1, qw_buffer_0, qw_buffer_1, *w_args, y_acc_buffer_e, K_div_k_buffer_e, rtp_activate_e)
            else:
                dequant_mm_e(y_buffer_e_0, y_buffer_e_1, x_buffer_e_0, x_buffer_e_1, qw_buffer_0, qw_buffer_1, w_buffer_s0, w_buffer_s1, y_acc_buffer_e, t_buffer_e, K_div_k_buffer_e, rtp_activate_e)
    
    @aie.mem(ct_e)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(x_prod_lock, 1)
            dma_bd_compat(x_buffer_e_0)
            lock_release(x_cons_lock, 1)
            aie.next_bd(block[2])
        
        with block[2]:
            lock_acquire(x_prod_lock, 1)
            dma_bd_compat(x_buffer_e_1)
            lock_release(x_cons_lock, 1)
            aie.next_bd(block[1])
        
        with block[3]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1, dest=block[4], chain=block[6])

        with block[4]:
            lock_acquire(qw_prod_lock, 2)
            dma_bd_compat(qw_buffer_0)
            lock_release(qw_cons_lock, 2)
            aie.next_bd(block[5])
            
        with block[5]:
            lock_acquire(qw_prod_lock, 2)
            dma_bd_compat(qw_buffer_1)
            lock_release(qw_cons_lock, 2)
            aie.next_bd(block[4])
            
        with block[6]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest=block[7], chain=block[9])

        with block[7]:
            lock_acquire(y_cons_lock, 1)
            dma_bd_compat(y_buffer_e_0)
            lock_release(y_prod_lock, 1)
            aie.next_bd(block[8])

        with block[8]:
            lock_acquire(y_cons_lock, 1)
            dma_bd_compat(y_buffer_e_1)
            lock_release(y_prod_lock, 1)
            aie.next_bd(block[7])

        with block[9]:
            aie.EndOp()

    @aie.core(ct_o, stack_size = 1024 * 4, **core_link_kwargs("dequant_mm_o.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            if SPLIT:
                dequant_mm_o(y_buffer_o_0, y_buffer_o_1, x_buffer_o_0, x_buffer_o_1, qw_buffer_0, qw_buffer_1, *w_args, y_acc_buffer_o, K_div_k_buffer_o, rtp_activate_o)
            else:
                dequant_mm_o(y_buffer_o_0, y_buffer_o_1, x_buffer_o_0, x_buffer_o_1, qw_buffer_0, qw_buffer_1, w_buffer_s0, w_buffer_s1, y_acc_buffer_o, t_buffer_o, K_div_k_buffer_o, rtp_activate_o)
    
    @aie.mem(ct_o)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(x_prod_lock_o, 1)
            dma_bd_compat(x_buffer_o_0)
            lock_release(x_cons_lock_o, 1)
            aie.next_bd(block[2])
        
        with block[2]:
            lock_acquire(x_prod_lock_o, 1)
            dma_bd_compat(x_buffer_o_1)
            lock_release(x_cons_lock_o, 1)
            aie.next_bd(block[1])
        
        with block[3]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest=block[4], chain=block[6])

        with block[4]:
            lock_acquire(y_cons_lock_o, 1)
            dma_bd_compat(y_buffer_o_0)
            lock_release(y_prod_lock_o, 1)
            aie.next_bd(block[5])

        with block[5]:
            lock_acquire(y_cons_lock_o, 1)
            dma_bd_compat(y_buffer_o_1)
            lock_release(y_prod_lock_o, 1)
            aie.next_bd(block[4])

        with block[6]:
            aie.EndOp()
            

def dequant_mm_memtile(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    x_mem_ty = mctx.x_mem_ty
    qw_mem_ty = mctx.qw_mem_ty
    y_mem_ty = mctx.y_mem_ty

    m = mctx.m
    k = mctx.k
    n = mctx.n
    k_slice = mctx.k_slice
    qw_size = mctx.qw_size
    # one k slice (256) of all m rows, in 32-bit words: the host packs x as [k slice][m16 group][128 k chunk][tiles]
    x_half = m * k * 9 // 8 // 4 // 2

    x_buffer_0 = aie.buffer(tile = mt, datatype = x_mem_ty, name = f"x_0_{mt_row}_{mt_col}")
    x_buffer_1 = aie.buffer(tile = mt, datatype = x_mem_ty, name = f"x_1_{mt_row}_{mt_col}")
    y_buffer_0 = aie.buffer(tile = mt, datatype = y_mem_ty, name = f"y_0_{mt_row}_{mt_col}")
    y_buffer_1 = aie.buffer(tile = mt, datatype = y_mem_ty, name = f"y_1_{mt_row}_{mt_col}")
    qw_buffer_0 = aie.buffer(tile = mt, datatype = qw_mem_ty, name = f"qw_0_{mt_row}_{mt_col}")
    qw_buffer_1 = aie.buffer(tile = mt, datatype = qw_mem_ty, name = f"qw_1_{mt_row}_{mt_col}")

    x_prod_lock = aie.lock(mt, lock_id = 0, init = 2)
    x_cons_lock_0 = aie.lock(mt, lock_id = 1, init = 0)
    x_cons_lock_1 = aie.lock(mt, lock_id = 2, init = 0)
    x_cons_lock_2 = aie.lock(mt, lock_id = 3, init = 0)
    x_cons_lock_3 = aie.lock(mt, lock_id = 4, init = 0)
    
    # y join: the four cores' tiles land concurrently (each S2MM channel takes one of the 4 producer
    # credits of a buffer and adds one consumer credit); the output DMA waits for all 4 and gives the 4 back
    y_prod_lock_0 = aie.lock(mt, lock_id = 5, init = 4)
    y_prod_lock_1 = aie.lock(mt, lock_id = 6, init = 4)
    y_cons_lock_0 = aie.lock(mt, lock_id = 7, init = 0)
    y_cons_lock_1 = aie.lock(mt, lock_id = 8, init = 0)

    qw_prod_lock = aie.lock(mt, lock_id = 10, init = 2)
    qw_cons_lock = aie.lock(mt, lock_id = 11, init = 0)

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest=block[1], chain=block[3])
        
        with block[1]:
            lock_acquire(x_prod_lock, 1)
            dma_bd_compat(x_buffer_0)
            lock_release(x_cons_lock_0, 1)
            aie.next_bd(block[2])
        
        with block[2]:
            lock_acquire(x_prod_lock, 1)
            dma_bd_compat(x_buffer_1)
            lock_release(x_cons_lock_0, 1)
            aie.next_bd(block[1])

        with block[3]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest=block[4], chain=block[12])

        # one send per k half of each buffer: both n slices of a k slice are resident in
        # the cores, so every x chunk is consumed once
        with block[4]:
            lock_acquire(x_cons_lock_0, 1)
            dma_bd_compat(x_buffer_0, offset = 0, len = x_half)
            lock_release(x_cons_lock_1, 1)
            aie.next_bd(block[5])

        with block[5]:
            lock_acquire(x_cons_lock_1, 1)
            dma_bd_compat(x_buffer_0, offset = x_half, len = x_half)
            lock_release(x_prod_lock, 1)
            aie.next_bd(block[6])

        with block[6]:
            lock_acquire(x_cons_lock_0, 1)
            dma_bd_compat(x_buffer_1, offset = 0, len = x_half)
            lock_release(x_cons_lock_1, 1)
            aie.next_bd(block[7])

        with block[7]:
            lock_acquire(x_cons_lock_1, 1)
            dma_bd_compat(x_buffer_1, offset = x_half, len = x_half)
            lock_release(x_prod_lock, 1)
            aie.next_bd(block[4])

        with block[12]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1, dest=block[13], chain=block[15])
        
        with block[13]:
            lock_acquire(y_prod_lock_0, 1) #, dimensions = [(m // 8, 512), (8, 8), (8, 64), (8, 1)]
            dma_bd_compat(y_buffer_0, offset = 0, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_0, 1)
            aie.next_bd(block[14])
        
        with block[14]:
            lock_acquire(y_prod_lock_1, 1)
            dma_bd_compat(y_buffer_1, offset = 0, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_1, 1)
            aie.next_bd(block[13])

        with block[15]:
            s3 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 2, dest=block[16], chain=block[18])
        
        with block[16]:
            lock_acquire(y_prod_lock_0, 1)
            dma_bd_compat(y_buffer_0, offset = m * n, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_0, 1)
            aie.next_bd(block[17])

        with block[17]:
            lock_acquire(y_prod_lock_1, 1)
            dma_bd_compat(y_buffer_1, offset = m * n, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_1, 1)
            aie.next_bd(block[16])
        
        with block[18]:
            s6 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 3, dest=block[19], chain=block[21])
        
        with block[19]:
            lock_acquire(y_prod_lock_0, 1)
            dma_bd_compat(y_buffer_0, offset = 2 * m * n, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_0, 1)
            aie.next_bd(block[20])
        
        with block[20]:
            lock_acquire(y_prod_lock_1, 1)
            dma_bd_compat(y_buffer_1, offset = 2 * m * n, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_1, 1)
            aie.next_bd(block[19])
        
        with block[21]:
            s7 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 4, dest=block[22], chain=block[24])

        with block[22]:
            lock_acquire(y_prod_lock_0, 1)
            dma_bd_compat(y_buffer_0, offset = 3 * m * n, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_0, 1)
            aie.next_bd(block[23])
        
        with block[23]:
            lock_acquire(y_prod_lock_1, 1)
            dma_bd_compat(y_buffer_1, offset = 3 * m * n, len = m * n, dimensions = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)])
            lock_release(y_cons_lock_1, 1)
            aie.next_bd(block[22])
        
        with block[24]:
            s8 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 1, dest=block[25], chain=block[27])
        
        with block[25]:
            lock_acquire(y_cons_lock_0, 4)
            dma_bd_compat(y_buffer_0, offset = 0, len = 4 * m * n, dimensions = [(m, n), (4, m * n), (n, 1)])
            lock_release(y_prod_lock_0, 4)
            aie.next_bd(block[26])
            
        with block[26]:
            lock_acquire(y_cons_lock_1, 4)
            dma_bd_compat(y_buffer_1, offset = 0, len = 4 * m * n, dimensions = [(m, n), (4, m * n), (n, 1)])
            lock_release(y_prod_lock_1, 4)
            aie.next_bd(block[25])
        
        with block[27]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 5, dest=block[28], chain=block[30])
        
        with block[28]:
            lock_acquire(qw_prod_lock, 1)
            dma_bd_compat(qw_buffer_0)
            lock_release(qw_cons_lock, 1)
            aie.next_bd(block[29])
        
        with block[29]:
            lock_acquire(qw_prod_lock, 1)
            dma_bd_compat(qw_buffer_1)
            lock_release(qw_cons_lock, 1)
            aie.next_bd(block[28])

        with block[30]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 2, dest=block[31], chain=block[33])
        
        with block[31]:
            lock_acquire(qw_cons_lock, 1)
            dma_bd_compat(qw_buffer_0)
            lock_release(qw_prod_lock, 1)
            aie.next_bd(block[32])
        
        with block[32]:
            lock_acquire(qw_cons_lock, 1)
            dma_bd_compat(qw_buffer_1)
            lock_release(qw_prod_lock, 1)
            aie.next_bd(block[31])

        with block[33]:
            aie.EndOp()


# core-local RTP addresses (K_div_k, rtp_act) the host writes; check_rtp.py and host/seq_gen.hpp hold the same values
RTP_EVEN = (49408, 49472)
RTP_ODD = (57344, 57408)


def _pin_rtp(mctx, row, col, kdiv, act):
    i32 = IntegerType.get_signless(32)
    for name, address in (("K_div_k", kdiv), ("rtp_act", act)):
        mctx.buffers[f"{name}_{row}_{col}"].owner.attributes["address"] = IntegerAttr.get(i32, address)


def _pinned_even_buffers(mctx, ct, row, col, x_ty, qw_ty, y_ty, y_acc_ty, w_ty):
    """Even tile of a pair: x ping/pong (bfp16, one m16 group each), the two qw buffers the pair shares, y,
    y_acc, n slice 0 of the shared bfp16 w tiles + scale tables, t_buf.  The 4 KB stack below them is the core's stack_size."""
    def pinned(ty, name, address):
        return aie.buffer(tile = ct, datatype = ty, name = f"{name}_{row}_{col}", address = address)
    x_0 = pinned(x_ty, "x_0", 4096)                   # 4608 B each -> 13312
    x_1 = pinned(x_ty, "x_1", 8704)
    y_acc = pinned(y_acc_ty, "y_acc", 13312)          # 32 KB -> 46080
    qw_0 = pinned(qw_ty, "w_0", 46080)                # 1152 B each -> 48384
    qw_1 = pinned(qw_ty, "w_1", 47232)
    y_0 = pinned(y_ty, "y_0", 48384)                  # 512 B each -> 49408
    y_1 = pinned(y_ty, "y_1", 48896)
    _pin_rtp(mctx, row, col, RTP_EVEN[0], RTP_EVEN[1])   # -> 49536
    w_s0 = pinned(w_ty, "ws0", 49536)                 # 11264 B -> 60800
    t_buf = pinned(mctx.t_ty, "tb", 60800)            # 4096 B -> 64896
    return x_0, x_1, qw_0, qw_1, y_0, y_1, y_acc, w_s0, t_buf


def _pinned_odd_buffers(mctx, ct_o, ct_o_row, ct_o_col, w_ty, x_ty, y_ty, y_acc_ty):
    """Odd tile: x, y_acc, n slice 1 of the shared bfp16 w tiles + scale tables, RTPs, y, t_buf."""
    def pinned(ty, name, address):
        return aie.buffer(tile = ct_o, datatype = ty, name = f"{name}_{ct_o_row}_{ct_o_col}", address = address)
    x_0 = pinned(x_ty, "x_0", 4096)
    x_1 = pinned(x_ty, "x_1", 8704)
    y_acc = pinned(y_acc_ty, "y_acc", 13312)          # -> 46080
    w = pinned(w_ty, "ws1", 46080)                    # 11264 B -> 57344
    _pin_rtp(mctx, ct_o_row, ct_o_col, RTP_ODD[0], RTP_ODD[1])   # -> 57472
    y_0 = pinned(y_ty, "y_0", 57472)
    y_1 = pinned(y_ty, "y_1", 57984)                  # -> 58496
    t_buf = pinned(mctx.t_ty, "tb", 58496)            # 4096 B -> 62592
    return w, x_0, x_1, y_0, y_1, y_acc, t_buf


def _pinned_even_buffers_split(mctx, ct, row, col):
    """Q1_SPLIT even tile: x ping/pong hold one 128 k chunk; 4 w pieces of 4608 B (3 above the RTPs, 1 below)."""
    def pinned(ty, name, address):
        return aie.buffer(tile = ct, datatype = ty, name = f"{name}_{row}_{col}", address = address)
    x_0 = pinned(mctx.x_ty, "x_0", 4096)              # 2304 B each -> 8704
    x_1 = pinned(mctx.x_ty, "x_1", 6400)
    y_acc = pinned(mctx.y_acc_ty, "y_acc", 8704)      # 32 KB -> 41472
    qw_0 = pinned(mctx.qw_ty, "w_0", 41472)           # 1152 B each -> 43776
    qw_1 = pinned(mctx.qw_ty, "w_1", 42624)
    y_0 = pinned(mctx.y_ty, "y_0", 43776)             # 512 B each -> 44800
    y_1 = pinned(mctx.y_ty, "y_1", 44288)
    w_e1 = pinned(mctx.w1_ty, "we1", 44800)           # -> 49408
    _pin_rtp(mctx, row, col, RTP_EVEN[0], RTP_EVEN[1])   # -> 49536
    w_e3 = pinned(mctx.w3_ty, "we3", 49536)           # 13824 B -> 63360
    return x_0, x_1, qw_0, qw_1, y_0, y_1, y_acc, w_e3, w_e1


def _pinned_odd_buffers_split(mctx, ct, row, col):
    """Q1_SPLIT odd tile: x, y_acc, 3 w pieces, y, RTPs, 1 w piece."""
    def pinned(ty, name, address):
        return aie.buffer(tile = ct, datatype = ty, name = f"{name}_{row}_{col}", address = address)
    x_0 = pinned(mctx.x_ty, "x_0", 4096)
    x_1 = pinned(mctx.x_ty, "x_1", 6400)
    y_acc = pinned(mctx.y_acc_ty, "y_acc", 8704)      # -> 41472
    w_o3 = pinned(mctx.w3_ty, "wo3", 41472)           # -> 55296
    y_0 = pinned(mctx.y_ty, "y_0", 55296)
    y_1 = pinned(mctx.y_ty, "y_1", 55808)             # -> 56320
    _pin_rtp(mctx, row, col, RTP_ODD[0], RTP_ODD[1])     # 57344 -> 57472
    w_o1 = pinned(mctx.w1_ty, "wo1", 57472)           # -> 62080
    return w_o3, w_o1, x_0, x_1, y_0, y_1, y_acc


def _pinned_even_buffers_w7(mctx, ct, row, col):
    """Q1_W7 even tile: x ping/pong hold one m16 group (both 128 k chunks); slice 0 / slice 1 w pieces above the RTPs."""
    def pinned(ty, name, address):
        return aie.buffer(tile = ct, datatype = ty, name = f"{name}_{row}_{col}", address = address)
    x_0 = pinned(mctx.x_ty, "x_0", 4096)              # 4608 B each -> 13312
    x_1 = pinned(mctx.x_ty, "x_1", 8704)
    y_acc = pinned(mctx.y_acc_ty, "y_acc", 13312)     # 32 KB -> 46080
    qw_0 = pinned(mctx.qw_ty, "w_0", 46080)           # 1152 B each -> 48384
    qw_1 = pinned(mctx.qw_ty, "w_1", 47232)
    y_0 = pinned(mctx.y_ty, "y_0", 48384)             # 512 B each -> 49408
    y_1 = pinned(mctx.y_ty, "y_1", 48896)
    _pin_rtp(mctx, row, col, RTP_EVEN[0], RTP_EVEN[1])   # -> 49536
    w_s0 = pinned(mctx.w3_ty, "we3", 49536)           # 4608 B each -> 58752
    w_s1 = pinned(mctx.w1_ty, "we1", 54144)
    return x_0, x_1, qw_0, qw_1, y_0, y_1, y_acc, w_s0, w_s1


def _pinned_odd_buffers_w7(mctx, ct, row, col):
    """Q1_W7 odd tile: x, y_acc, slice 0 / slice 1 w pieces, y, RTPs."""
    def pinned(ty, name, address):
        return aie.buffer(tile = ct, datatype = ty, name = f"{name}_{row}_{col}", address = address)
    x_0 = pinned(mctx.x_ty, "x_0", 4096)
    x_1 = pinned(mctx.x_ty, "x_1", 8704)
    y_acc = pinned(mctx.y_acc_ty, "y_acc", 13312)     # -> 46080
    w_s0 = pinned(mctx.w3_ty, "wo3", 46080)           # 4608 B each -> 55296
    w_s1 = pinned(mctx.w1_ty, "wo1", 50688)
    y_0 = pinned(mctx.y_ty, "y_0", 55296)
    y_1 = pinned(mctx.y_ty, "y_1", 55808)             # -> 56320
    _pin_rtp(mctx, row, col, RTP_ODD[0], RTP_ODD[1])     # 57344 -> 57472
    return w_s0, w_s1, x_0, x_1, y_0, y_1, y_acc
