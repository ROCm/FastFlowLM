# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace.events import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace.events import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from typing import List
from utils import mlir_context, tile_with_location, connect_dma, connect_port, lock_acquire, lock_release

# Core memory map, as offsets from the top of the stack. These are the addresses
# the removed --alloc-scheme=basic-sequential gave the buffers, and the two
# vision overlays (../vision_overlay, ../vision_overlay2) pack this design's
# buffers and the matmul's into one arena built on them, so pin them back.
# Read out of the engine's own copy of the overlay register tables, in
# FLM_DLL/detail/minicpm_v_4_7_q80_npu/image/npu/vision_overlay_configs.hpp:
# each core DMA BD word 0 holds its buffer's base address. q, s and y have no
# BD of their own; they fill the gap below the buffers that do. The variants
# differ only in their stack (8 KB on its own, 3 KB inside an overlay), so one
# table of offsets serves all of them.
CT_Y_OFFSET = 0
CT_S_OFFSET = 18432
CT_Q_OFFSET = 34816
CT_IN_OFFSET = (44032, 46336)
CT_Q_SLICE_OFFSET = (48640, 48768)
CT_O_OFFSET = (48896, 49024)
CT_L_OFFSET = 49152      # the RTP; iron/attn_aie.py pins it

# Memtile addresses, from the same tables. Only the 64-row even memtile moves:
# its q buffers are bigger than one 64 KB bank, so the old allocator packed the
# o buffers in right behind them while upstream starts them on a bank boundary.
MT_Q_ADDR = {64: (0, 73728), 48: (0, 65536)}
MT_IN_ADDR = (0, 65536)
MT_EVEN_O_ADDR = {64: (147456, 184320), 48: (131072, 196608)}
MT_ODD_O_ADDR = (131072, 196608)


def attn_cttile(tile: tile_with_location, mctx: mlir_context):

    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    attn = mctx.attn
    o_ty = mctx.o_ty
    q_slice_ty = mctx.q_slice_ty
    q_ty = mctx.q_ty
    in_ty = mctx.in_ty
    s_ty = mctx.s_ty
    y_ty = mctx.y_ty
    L_buffer = mctx.buffers[f"L_attn_core_{ct_row}_{ct_col}"]

    stack = mctx.stack_size
    q_buffer_0 = aie.buffer(tile = ct, datatype = q_slice_ty, name = f"q_0_{ct_row}_{ct_col}", address = stack + CT_Q_SLICE_OFFSET[0])
    q_buffer_1 = aie.buffer(tile = ct, datatype = q_slice_ty, name = f"q_1_{ct_row}_{ct_col}", address = stack + CT_Q_SLICE_OFFSET[1])
    q_buffer = aie.buffer(tile = ct, datatype = q_ty, name = f"q_{ct_row}_{ct_col}", address = stack + CT_Q_OFFSET)

    in_buffer_0 = aie.buffer(tile = ct, datatype = in_ty, name = f"in_0_{ct_row}_{ct_col}", address = stack + CT_IN_OFFSET[0])
    in_buffer_1 = aie.buffer(tile = ct, datatype = in_ty, name = f"in_1_{ct_row}_{ct_col}", address = stack + CT_IN_OFFSET[1])
    o_buffer_0 = aie.buffer(tile = ct, datatype = o_ty, name = f"o_0_{ct_row}_{ct_col}", address = stack + CT_O_OFFSET[0])
    o_buffer_1 = aie.buffer(tile = ct, datatype = o_ty, name = f"o_1_{ct_row}_{ct_col}", address = stack + CT_O_OFFSET[1])
    s_buffer = aie.buffer(tile = ct, datatype = s_ty, name = f"s_{ct_row}_{ct_col}", address = stack + CT_S_OFFSET)
    y_buffer = aie.buffer(tile = ct, datatype = y_ty, name = f"y_{ct_row}_{ct_col}", address = stack + CT_Y_OFFSET)
    
    q_prod_lock = aie.lock(ct, lock_id = 0, init = 2)
    q_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    in_prod_lock = aie.lock(ct, lock_id = 2, init = 2)
    in_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    o_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    o_cons_lock = aie.lock(ct, lock_id = 5, init = 0)

    # Upstream mlir-aie: link_with moved from aie.core() to external_func().
    @aie.core(ct, stack_size = mctx.stack_size)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            attn(o_buffer_0, o_buffer_1, q_buffer_0, q_buffer_1, q_buffer, in_buffer_0, in_buffer_1, s_buffer, y_buffer, L_buffer, ct_col & 0x1, mctx.lq)
    
    @aie.mem(ct)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(q_prod_lock, 1)
            aie.dma_bd(q_buffer_0)
            lock_release(q_cons_lock, 1)
            aie.next_bd(block[2]) 
        
        with block[2]:
            lock_acquire(q_prod_lock, 1)
            aie.dma_bd(q_buffer_1)
            lock_release(q_cons_lock, 1)
            aie.next_bd(block[1])

        with block[3]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[6])
        
        with block[4]:
            lock_acquire(in_prod_lock, 1)
            aie.dma_bd(in_buffer_0)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[5])
        
        with block[5]:
            lock_acquire(in_prod_lock, 1)
            aie.dma_bd(in_buffer_1)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[4])
        
        with block[6]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[7], chain=block[9])
        
        with block[7]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_0)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[8])
        
        with block[8]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_1)
            lock_release(o_prod_lock, 1)
            aie.next_bd(block[7])
        
        with block[9]:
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

    q_address = MT_Q_ADDR[lq]
    o_address = MT_EVEN_O_ADDR[lq]
    q_buffer_0 = aie.buffer(tile = mt, datatype = q_mem_ty, name = f"q_0_{mt_row}_{mt_col}", address = q_address[0])
    q_buffer_1 = aie.buffer(tile = mt, datatype = q_mem_ty, name = f"q_1_{mt_row}_{mt_col}", address = q_address[1])
    o_buffer_0 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_0_{mt_row}_{mt_col}", address = o_address[0])
    o_buffer_1 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_1_{mt_row}_{mt_col}", address = o_address[1])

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
            aie.dma_bd(q_buffer_0, offset = 0, transfer_len = lq_mt * d)
            lock_release(q_cons_lock_0, 1)
            aie.next_bd(block[2])
        
        with block[2]:
            lock_acquire(q_prod_lock_0, 1)
            aie.dma_bd(q_buffer_1, offset = 0, transfer_len = lq_mt * d)
            lock_release(q_cons_lock_0, 1)
            aie.next_bd(block[1])
        
        with block[3]:
            s6 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[6])
        
        with block[4]:
            lock_acquire(q_prod_lock_1, 1)
            aie.dma_bd(q_buffer_0, offset = lq_mt * d, transfer_len = lq_mt * d)
            lock_release(q_cons_lock_2, 1)
            aie.next_bd(block[5])
        
        with block[5]:
            lock_acquire(q_prod_lock_1, 1)
            aie.dma_bd(q_buffer_1, offset = lq_mt * d, transfer_len = lq_mt * d)
            lock_release(q_cons_lock_2, 1)
            aie.next_bd(block[4])
        
        with block[6]:
            s7 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[7], chain=block[9])
        
        with block[7]:
            lock_acquire(q_cons_lock_0, 1)
            aie.dma_bd(q_buffer_0, offset = 0, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_cons_lock_1, 1)
            aie.next_bd(block[8])
            
        with block[8]:
            lock_acquire(q_cons_lock_0, 1)
            aie.dma_bd(q_buffer_1, offset = 0, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_cons_lock_1, 1)
            aie.next_bd(block[7])
        
        with block[9]:
            s8 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 1, dest=block[10], chain=block[12])
        
        with block[10]:
            lock_acquire(q_cons_lock_1, 1)
            aie.dma_bd(q_buffer_0, offset = lq_ct * d, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_prod_lock_0, 1)
            aie.next_bd(block[11])

        with block[11]:
            lock_acquire(q_cons_lock_1, 1)
            aie.dma_bd(q_buffer_1, offset = lq_ct * d, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_prod_lock_0, 1)
            aie.next_bd(block[10])
        
        with block[12]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 2, dest=block[13], chain=block[15])
        
        with block[13]:
            lock_acquire(q_cons_lock_2, 1)
            aie.dma_bd(q_buffer_0, offset = 2 * lq_ct * d, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_cons_lock_3, 1)
            aie.next_bd(block[14])
        
        with block[14]:
            lock_acquire(q_cons_lock_2, 1)
            aie.dma_bd(q_buffer_1, offset = 2 * lq_ct * d, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_cons_lock_3, 1)
            aie.next_bd(block[13])
        
        with block[15]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 3, dest=block[16], chain=block[18])

        with block[16]:
            lock_acquire(q_cons_lock_3, 1)
            aie.dma_bd(q_buffer_0, offset = 3 * lq_ct * d, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_prod_lock_1, 1)
            aie.next_bd(block[17])
        
        with block[17]:
            lock_acquire(q_cons_lock_3, 1)
            aie.dma_bd(q_buffer_1, offset = 3 * lq_ct * d, transfer_len = lq_ct * d, sizes = [dim[0] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(q_prod_lock_1, 1)
            aie.next_bd(block[16])
    
        with block[18]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 2, dest=block[19], chain=block[21])
        
        with block[19]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_0, offset = 0, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[20])

        with block[20]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_1, offset = 0, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[19])
        
        with block[21]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 3, dest=block[22], chain=block[24])
        
        with block[22]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_0, offset = lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[23])
        
        with block[23]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_1, offset = lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[22])
        
        with block[24]:
            s11 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 4, dest=block[25], chain=block[27])
        
        with block[25]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_0, offset = 2 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[26])
        
        with block[26]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_1, offset = 2 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[25])
        
        with block[27]:
            s12 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 5, dest=block[28], chain=block[30])

        with block[28]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_0, offset = 3 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[29])
        
        with block[29]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_1, offset = 3 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[28])

        with block[30]:
            s12 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 5, dest=block[31], chain=block[33])
        
        with block[31]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_0)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[32])
        
        with block[32]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_1)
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
    d = mctx.d

    in_buffer_0 = aie.buffer(tile = mt, datatype = in_mem_ty, name = f"in_0_{mt_row}_{mt_col}", address = MT_IN_ADDR[0])
    in_buffer_1 = aie.buffer(tile = mt, datatype = in_mem_ty, name = f"in_1_{mt_row}_{mt_col}", address = MT_IN_ADDR[1])
    o_buffer_0 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_0_{mt_row}_{mt_col}", address = MT_ODD_O_ADDR[0])
    o_buffer_1 = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_1_{mt_row}_{mt_col}", address = MT_ODD_O_ADDR[1])

    k_prod_lock = aie.lock(mt, lock_id = 0, init = 2)
    k_cons_lock = aie.lock(mt, lock_id = 1, init = 0)
    v_prod_lock = aie.lock(mt, lock_id = 2, init = 2)
    v_cons_lock = aie.lock(mt, lock_id = 3, init = 0)

    o_prod_lock_0 = aie.lock(mt, lock_id = 4, init = 2)
    o_prod_lock_1 = aie.lock(mt, lock_id = 5, init = 0)
    o_prod_lock_2 = aie.lock(mt, lock_id = 6, init = 0)
    o_prod_lock_3 = aie.lock(mt, lock_id = 7, init = 0)
    o_cons_lock = aie.lock(mt, lock_id = 8, init = 0)

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])
        
        with block[1]:
            lock_acquire(k_prod_lock, 1)
            aie.dma_bd(in_buffer_0, offset = 0, transfer_len = lk_mt * d, sizes = [dim[0] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]], strides = [dim[1] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]])
            lock_release(k_cons_lock, 1)
            aie.next_bd(block[2])
        
        with block[2]:
            lock_acquire(k_prod_lock, 1)
            aie.dma_bd(in_buffer_1, offset = 0, transfer_len = lk_mt * d, sizes = [dim[0] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]], strides = [dim[1] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]])
            lock_release(k_cons_lock, 1)
            aie.next_bd(block[1])
        
        with block[3]:
            s6 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[4], chain=block[6])
        
        with block[4]:
            lock_acquire(v_prod_lock, 1)
            aie.dma_bd(in_buffer_0, offset = lk_mt * d, transfer_len = lk_mt * d, sizes = [dim[0] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]], strides = [dim[1] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]])
            lock_release(v_cons_lock, 1)
            aie.next_bd(block[5])
        
        with block[5]:
            lock_acquire(v_prod_lock, 1)
            aie.dma_bd(in_buffer_1, offset = lk_mt * d, transfer_len = lk_mt * d, sizes = [dim[0] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]], strides = [dim[1] for dim in [(lk_mt // lk, lk * d), (lk, 8), (d // 8, lk * 8), (8, 1)]])
            lock_release(v_cons_lock, 1)
            aie.next_bd(block[4])
        
        with block[6]:
            s7 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[7], chain=block[11])
        # each K/V chunk once (no per-q-tile replay): K ping, V ping, K pong, V pong
        with block[7]:
            lock_acquire(k_cons_lock, 1)
            aie.dma_bd(in_buffer_0, offset = 0, transfer_len = lk_mt * d)
            lock_release(k_prod_lock, 1)
            aie.next_bd(block[8])

        with block[8]:
            lock_acquire(v_cons_lock, 1)
            aie.dma_bd(in_buffer_0, offset = lk_mt * d, transfer_len = lk_mt * d)
            lock_release(v_prod_lock, 1)
            aie.next_bd(block[9])

        with block[9]:
            lock_acquire(k_cons_lock, 1)
            aie.dma_bd(in_buffer_1, offset = 0, transfer_len = lk_mt * d)
            lock_release(k_prod_lock, 1)
            aie.next_bd(block[10])

        with block[10]:
            lock_acquire(v_cons_lock, 1)
            aie.dma_bd(in_buffer_1, offset = lk_mt * d, transfer_len = lk_mt * d)
            lock_release(v_prod_lock, 1)
            aie.next_bd(block[7])

        with block[11]:
            s8 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 2, dest=block[12], chain=block[14])
        
        with block[12]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_0, offset = 0, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[13])
        
        with block[13]:
            lock_acquire(o_prod_lock_0, 1)
            aie.dma_bd(o_buffer_1, offset = 0, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_1, 1)
            aie.next_bd(block[12])
        
        with block[14]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 3, dest=block[15], chain=block[17])
        
        with block[15]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_0, offset = lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[16])

        with block[16]:
            lock_acquire(o_prod_lock_1, 1)
            aie.dma_bd(o_buffer_1, offset = lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_2, 1)
            aie.next_bd(block[15])
        
        with block[17]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 4, dest=block[18], chain=block[20])
        
        with block[18]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_0, offset = 2 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[19])
        
        with block[19]:
            lock_acquire(o_prod_lock_2, 1)
            aie.dma_bd(o_buffer_1, offset = 2 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_prod_lock_3, 1)
            aie.next_bd(block[18])
        
        with block[20]:
            s11 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 5, dest=block[21], chain=block[23])
        
        with block[21]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_0, offset = 3 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[22])
        
        with block[22]:
            lock_acquire(o_prod_lock_3, 1)
            aie.dma_bd(o_buffer_1, offset = 3 * lq * d, transfer_len = lq * d, sizes = [dim[0] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]], strides = [dim[1] for dim in [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]])
            lock_release(o_cons_lock, 1)
            aie.next_bd(block[21])
        
        with block[23]:
            s12 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 5, dest=block[24], chain=block[26])
        
        with block[24]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_0)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[25])
        
        with block[25]:
            lock_acquire(o_cons_lock, 1)
            aie.dma_bd(o_buffer_1)
            lock_release(o_prod_lock_0, 1)
            aie.next_bd(block[24])
        
        with block[26]:
            aie.EndOp()