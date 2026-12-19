# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
try:
    from aie.helpers.dialects.scf import _for as range_
except ImportError:
    from aie.helpers.dialects.scf import _for as range_
from typing import List
from utils import mlir_context, tile_with_location, connect_dma, connect_port, lock_acquire, lock_release, dma_bd_compat, core_link_kwargs

# Core and memtile addresses the removed --alloc-scheme=basic-sequential gave
# these buffers. ../prefill_overlay packs this design's buffers and the matmul's
# into one arena right after the 3 KB stack, and the engine's register tables
# are built on these addresses, so upstream must put every buffer back.
# Read out of the engine's own copy of those tables, in
# FLM_DLL/detail/minicpm_v_4_7_q80_npu/minicpm_v_q80_pf_overlay_configs.hpp:
# each core and memtile DMA BD word 0 / word 1 carries its buffer's base
# address. s, m and y have no BD of their own; they fill the gaps between the
# buffers that do. The last buffer ends at 0xFB60, the DISPATCH_ADDR that
# minicpm_v_q80_pf_overlay_layout.hpp records.
CT_Y_ADDR = 3072          # right after the 3 KB stack
CT_Q_ADDR = 35840
CT_S_ADDR = 45056
CT_IN_ADDR = (53248, 57856)
CT_M_ADDR = 62464
CT_JUNK_ADDR = 63488
CT_O_ADDR = (64000, 64128)
# The three RTPs follow at 64256, 64288 and 64320; iron/attn_aie.py pins those.

MT_Q_ADDR = (0, 73728)     # even memtile
MT_IN_ADDR = (0, 73728)    # odd memtile
MT_O_ADDR = (147456, 212992)   # both; upstream starts these on bank boundaries instead


def attn_cttile(tile: tile_with_location, mctx: mlir_context):

    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    attn = mctx.attn
    o_ty = mctx.o_ty
    q_ty = mctx.q_ty
    in_ty = mctx.in_ty
    s_ty = mctx.s_ty
    m_ty = mctx.m_ty
    y_ty = mctx.y_ty
    L_begin_buffer = mctx.buffers[f"L_begin_attn_core_{ct_row}_{ct_col}"]
    L_chunks_buffer = mctx.buffers[f"L_chunks_attn_core_{ct_row}_{ct_col}"]
    window_size_buffer = mctx.buffers[f"window_size_attn_core_{ct_row}_{ct_col}"]

    q_buffer = aie.buffer(tile = ct, datatype = q_ty, name = f"q_{ct_row}_{ct_col}", address = CT_Q_ADDR)
    in_buffer_0 = aie.buffer(tile = ct, datatype = in_ty, name = f"in_0_{ct_row}_{ct_col}", address = CT_IN_ADDR[0])
    in_buffer_1 = aie.buffer(tile = ct, datatype = in_ty, name = f"in_1_{ct_row}_{ct_col}", address = CT_IN_ADDR[1])
    o_buffer_0 = aie.buffer(tile = ct, datatype = o_ty, name = f"o_0_{ct_row}_{ct_col}", address = CT_O_ADDR[0])
    o_buffer_1 = aie.buffer(tile = ct, datatype = o_ty, name = f"o_1_{ct_row}_{ct_col}", address = CT_O_ADDR[1])
    s_buffer = aie.buffer(tile = ct, datatype = s_ty, name = f"s_{ct_row}_{ct_col}", address = CT_S_ADDR)
    m_buffer = aie.buffer(tile = ct, datatype = m_ty, name = f"m_{ct_row}_{ct_col}", address = CT_M_ADDR)
    y_buffer = aie.buffer(tile = ct, datatype = y_ty, name = f"y_{ct_row}_{ct_col}", address = CT_Y_ADDR)
    junk_buffer = aie.buffer(tile = ct, datatype = mctx.junk_ty, name = f"junk_{ct_row}_{ct_col}", address = CT_JUNK_ADDR)
    row_bfp = mctx.row_bfp
    lq_ct = mctx.lq_ct
    
    q_prod_lock = aie.lock(ct, lock_id = 0, init = 1)
    q_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    in_prod_lock = aie.lock(ct, lock_id = 2, init = 2)
    in_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    o_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    o_cons_lock = aie.lock(ct, lock_id = 5, init = 0)

    @aie.core(ct, **core_link_kwargs("attn.o"), stack_size = 1024*3)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            attn(o_buffer_0, o_buffer_1, q_buffer, in_buffer_0, in_buffer_1, s_buffer, m_buffer, y_buffer, L_begin_buffer, L_chunks_buffer, window_size_buffer, ct_row - 2, ct_col & 0x1)
    
    @aie.mem(ct)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[2])

        # the memtile sends both cores of a row the same 64 q rows; this core keeps its 32 (first half on even
        # columns) and writes the other 32 (2304 words) over and over into 99 words of junk
        with block[1]:
            if (ct_col & 0x1) == 0:
                lock_acquire(q_prod_lock, 1)
                dma_bd_compat(q_buffer)
                lock_release(q_cons_lock, 1)
            else:
                dma_bd_compat(junk_buffer, offset = 0, len = lq_ct * row_bfp // 2, dimensions = [(lq_ct * row_bfp // 2 // 64, 1), (64, 1)])
            aie.next_bd(block[9])

        with block[9]:
            if (ct_col & 0x1) == 0:
                dma_bd_compat(junk_buffer, offset = 0, len = lq_ct * row_bfp // 2, dimensions = [(lq_ct * row_bfp // 2 // 64, 1), (64, 1)])
            else:
                lock_acquire(q_prod_lock, 1)
                dma_bd_compat(q_buffer)
                lock_release(q_cons_lock, 1)
            aie.next_bd(block[1])

        with block[2]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[3], chain=block[5])
        
        with block[3]:
            lock_acquire(in_prod_lock, 1)
            dma_bd_compat(in_buffer_0)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[4])
        
        with block[4]:
            lock_acquire(in_prod_lock, 1)
            dma_bd_compat(in_buffer_1)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[3])
        
        with block[5]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[6], chain=block[8])
        
        with block[6]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_0)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[7])
        
        with block[7]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_1)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[6])
        
        with block[8]:
            aie.EndOp()

def attn_memtile_even(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    q_mem_ty = mctx.q_mem_ty
    o_mem_ty = mctx.o_mem_ty

    lq_mt = mctx.lq_mt
    lq_ct = mctx.lq_ct
    lq = mctx.lq
    d = mctx.d
    row_bfp = mctx.row_bfp

    q_buffer_0 = aie.buffer(tile = mt, datatype = q_mem_ty, name = f"q_0_{mt_row}_{mt_col}", address = MT_Q_ADDR[0])
    q_buffer_1 = aie.buffer(tile = mt, datatype = q_mem_ty, name = f"q_1_{mt_row}_{mt_col}", address = MT_Q_ADDR[1])
    o_buffer_0 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_0_{mt_row}_{mt_col}", address = MT_O_ADDR[0])
    o_buffer_1 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_1_{mt_row}_{mt_col}", address = MT_O_ADDR[1])

    q_prod_lock_0 = aie.lock(mt, lock_id = 0, init = 2)
    q_cons_lock_0 = aie.lock(mt, lock_id = 1, init = 0)
    q_cons_lock_1 = aie.lock(mt, lock_id = 3, init = 0)
    q_prod_lock_1 = aie.lock(mt, lock_id = 4, init = 2)
    q_cons_lock_2 = aie.lock(mt, lock_id = 5, init = 0)
    q_cons_lock_3 = aie.lock(mt, lock_id = 6, init = 0)
    o_prod_lock_0 = aie.lock(mt, lock_id = 7, init = 2)
    o_prod_lock_1 = aie.lock(mt, lock_id = 8, init = 0)
    o_prod_lock_2 = aie.lock(mt, lock_id = 9, init = 0)
    o_prod_lock_3 = aie.lock(mt, lock_id = 10, init = 0)
    o_cons_lock = aie.lock(mt, lock_id = 11, init = 0)

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])
        
        with block[1]:
            lock_acquire(q_prod_lock_0, 1)
            dma_bd_compat(q_buffer_0, offset = 0, len = lq_mt * row_bfp)
            lock_release(q_cons_lock_0, 1)
            aie.next_bd(block[2])
        
        with block[2]:
            lock_acquire(q_prod_lock_0, 1)
            dma_bd_compat(q_buffer_1, offset = 0, len = lq_mt * row_bfp)
            lock_release(q_cons_lock_0, 1)
            aie.next_bd(block[1])
        
        with block[3]:
            s6 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[6])
        
        with block[4]:
            lock_acquire(q_prod_lock_1, 1)
            dma_bd_compat(q_buffer_0, offset = lq_mt * row_bfp, len = lq_mt * row_bfp)
            lock_release(q_cons_lock_2, 1)
            aie.next_bd(block[5])
        
        with block[5]:
            lock_acquire(q_prod_lock_1, 1)
            dma_bd_compat(q_buffer_1, offset = lq_mt * row_bfp, len = lq_mt * row_bfp)
            lock_release(q_cons_lock_2, 1)
            aie.next_bd(block[4])
        
        with block[6]:
            s7 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[7], chain=block[9])
        
        with block[7]:
            lock_acquire(q_cons_lock_0, 1)
            dma_bd_compat(q_buffer_0, offset = 0, len = 2 * lq_ct * row_bfp)
            lock_release(q_cons_lock_1, 1)
            aie.next_bd(block[8])
            
        with block[8]:
            lock_acquire(q_cons_lock_0, 1)
            dma_bd_compat(q_buffer_1, offset = 0, len = 2 * lq_ct * row_bfp)
            lock_release(q_cons_lock_1, 1)
            aie.next_bd(block[7])
        
        with block[9]:
            s8 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 1, dest=block[10], chain=block[12])
        
        with block[10]:
            lock_acquire(q_cons_lock_1, 1)
            dma_bd_compat(q_buffer_0, offset = 2 * lq_ct * row_bfp, len = 2 * lq_ct * row_bfp)
            lock_release(q_prod_lock_0, 1)
            aie.next_bd(block[11])

        with block[11]:
            lock_acquire(q_cons_lock_1, 1)
            dma_bd_compat(q_buffer_1, offset = 2 * lq_ct * row_bfp, len = 2 * lq_ct * row_bfp)
            lock_release(q_prod_lock_0, 1)
            aie.next_bd(block[10])
        
        with block[12]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 2, dest=block[13], chain=block[15])
        
        with block[13]:
            lock_acquire(q_cons_lock_2, 1)
            dma_bd_compat(q_buffer_0, offset = 4 * lq_ct * row_bfp, len = 2 * lq_ct * row_bfp)
            lock_release(q_cons_lock_3, 1)
            aie.next_bd(block[14])
        
        with block[14]:
            lock_acquire(q_cons_lock_2, 1)
            dma_bd_compat(q_buffer_1, offset = 4 * lq_ct * row_bfp, len = 2 * lq_ct * row_bfp)
            lock_release(q_cons_lock_3, 1)
            aie.next_bd(block[13])
        
        with block[15]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 3, dest=block[16], chain=block[18])

        with block[16]:
            lock_acquire(q_cons_lock_3, 1)
            dma_bd_compat(q_buffer_0, offset = 6 * lq_ct * row_bfp, len = 2 * lq_ct * row_bfp)
            lock_release(q_prod_lock_1, 1)
            aie.next_bd(block[17])
        
        with block[17]:
            lock_acquire(q_cons_lock_3, 1)
            dma_bd_compat(q_buffer_1, offset = 6 * lq_ct * row_bfp, len = 2 * lq_ct * row_bfp)
            lock_release(q_prod_lock_1, 1)
            aie.next_bd(block[16])
    
        with block[18]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 2, dest=block[19], chain=block[21])
        
        with block[19]:
            lock_acquire(o_prod_lock_0, 1)
            dma_bd_compat(o_buffer_0, offset = 0, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[20])

        with block[20]:
            lock_acquire(o_prod_lock_0, 1)
            dma_bd_compat(o_buffer_1, offset = 0, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[19])
        
        with block[21]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 3, dest=block[22], chain=block[24])
        
        with block[22]:
            lock_acquire(o_prod_lock_1, 1)
            dma_bd_compat(o_buffer_0, offset = lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[23])
        
        with block[23]:
            lock_acquire(o_prod_lock_1, 1)
            dma_bd_compat(o_buffer_1, offset = lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[22])
        
        with block[24]:
            s11 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 4, dest=block[25], chain=block[27])
        
        with block[25]:
            lock_acquire(o_prod_lock_2, 1)
            dma_bd_compat(o_buffer_0, offset = 2 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[26])
        
        with block[26]:
            lock_acquire(o_prod_lock_2, 1)
            dma_bd_compat(o_buffer_1, offset = 2 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[25])
        
        with block[27]:
            s12 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 5, dest=block[28], chain=block[30])

        with block[28]:
            lock_acquire(o_prod_lock_3, 1)
            dma_bd_compat(o_buffer_0, offset = 3 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[29])
        
        with block[29]:
            lock_acquire(o_prod_lock_3, 1)
            dma_bd_compat(o_buffer_1, offset = 3 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[28])

        with block[30]:
            s12 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 5, dest=block[31], chain=block[33])
        
        with block[31]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_0)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[32])
        
        with block[32]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_1)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[31])
        
        with block[33]:
            aie.EndOp()

def attn_memtile_odd(tile: tile_with_location, mctx: mlir_context):
    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    in_mem_ty = mctx.in_mem_ty
    o_mem_ty = mctx.o_mem_ty
    lk_mt = mctx.lk_mt
    lk = mctx.lk
    lq = mctx.lq
    lq_ct = mctx.lq_ct
    d = mctx.d
    row_bfp = mctx.row_bfp

    in_buffer_0 = aie.buffer(tile = mt, datatype = in_mem_ty, name = f"in_0_{mt_row}_{mt_col}", address = MT_IN_ADDR[0])
    in_buffer_1 = aie.buffer(tile = mt, datatype = in_mem_ty, name = f"in_1_{mt_row}_{mt_col}", address = MT_IN_ADDR[1])
    o_buffer_0 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_0_{mt_row}_{mt_col}", address = MT_O_ADDR[0])
    o_buffer_1 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_1_{mt_row}_{mt_col}", address = MT_O_ADDR[1])

    in_prod_lock = aie.lock(mt, lock_id = 0, init = 4)
    in_cons_lock = aie.lock(mt, lock_id = 1, init = 0)

    o_prod_lock_0 = aie.lock(mt, lock_id = 2, init = 2)
    o_prod_lock_1 = aie.lock(mt, lock_id = 3, init = 0)
    o_prod_lock_2 = aie.lock(mt, lock_id = 4, init = 0)
    o_prod_lock_3 = aie.lock(mt, lock_id = 5, init = 0)
    o_cons_lock = aie.lock(mt, lock_id = 6, init = 0)

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])
        
        with block[1]:
            lock_acquire(in_prod_lock, 1)
            dma_bd_compat(in_buffer_0, offset = 0, len = lk_mt * row_bfp)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[2])
        
        with block[2]:
            lock_acquire(in_prod_lock, 1)
            dma_bd_compat(in_buffer_1, offset = 0, len = lk_mt * row_bfp)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[1])
        
        with block[3]:
            s6 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[6])
        
        with block[4]:
            lock_acquire(in_prod_lock, 1)
            dma_bd_compat(in_buffer_0, offset = lk_mt * row_bfp, len = lk_mt * row_bfp)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[5])
        
        with block[5]:
            lock_acquire(in_prod_lock, 1)
            dma_bd_compat(in_buffer_1, offset = lk_mt * row_bfp, len = lk_mt * row_bfp)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[4])
        
        with block[6]:
            s7 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[7], chain=block[9])
        
        with block[7]:
            lock_acquire(in_cons_lock, 2)
            dma_bd_compat(in_buffer_0, offset = 0, len = 2 * lk_mt * row_bfp)
            lock_release(in_prod_lock, 2)
            aie.next_bd(block[8])
            
        with block[8]:
            lock_acquire(in_cons_lock, 2)
            dma_bd_compat(in_buffer_1, offset = 0, len = 2 * lk_mt * row_bfp)
            lock_release(in_prod_lock, 2)
            aie.next_bd(block[7])
        
        with block[9]:
            s8 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 2, dest=block[10], chain=block[12])
        
        with block[10]:
            lock_acquire(o_prod_lock_0, 1)
            dma_bd_compat(o_buffer_0, offset = 0, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[11])
        
        with block[11]:
            lock_acquire(o_prod_lock_0, 1)
            dma_bd_compat(o_buffer_1, offset = 0, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[10])
        
        with block[12]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 3, dest=block[13], chain=block[15])
        
        with block[13]:
            lock_acquire(o_prod_lock_1, 1)
            dma_bd_compat(o_buffer_0, offset = lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[14])

        with block[14]:
            lock_acquire(o_prod_lock_1, 1)
            dma_bd_compat(o_buffer_1, offset = lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[13])
        
        with block[15]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 4, dest=block[16], chain=block[18])
        
        with block[16]:
            lock_acquire(o_prod_lock_2, 1)
            dma_bd_compat(o_buffer_0, offset = 2 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[17])
        
        with block[17]:
            lock_acquire(o_prod_lock_2, 1)
            dma_bd_compat(o_buffer_1, offset = 2 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[16])
        
        with block[18]:
            s11 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 5, dest=block[19], chain=block[21])
        
        with block[19]:
            lock_acquire(o_prod_lock_3, 1)
            dma_bd_compat(o_buffer_0, offset = 3 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[20])
        
        with block[20]:
            lock_acquire(o_prod_lock_3, 1)
            dma_bd_compat(o_buffer_1, offset = 3 * lq_ct * d, len = lq_ct * d, dimensions = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[19])
        
        with block[21]:
            s12 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 5, dest=block[22], chain=block[24])
        
        with block[22]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_0)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[23])
        
        with block[23]:
            lock_acquire(o_cons_lock, 1)
            dma_bd_compat(o_buffer_1)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[22])
        
        with block[24]:
            aie.EndOp()