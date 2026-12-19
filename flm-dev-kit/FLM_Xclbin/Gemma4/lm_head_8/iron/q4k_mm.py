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

def lm_head_tile(tile: tile_with_location, mctx: mlir_context):

    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    qmm = mctx.qmm
    x_ty = mctx.x_ty
    w_ty = mctx.w_ty
    y_ty = mctx.y_ty
    rtp_ty = mctx.rtp_ty

    x_buffer   = aie.buffer(tile = ct, datatype = x_ty, name = f"x_{ct_row}_{ct_col}")
    w_buffer_0 = aie.buffer(tile = ct, datatype = w_ty, name = f"w_0_{ct_row}_{ct_col}")
    w_buffer_1 = aie.buffer(tile = ct, datatype = w_ty, name = f"w_1_{ct_row}_{ct_col}")
    y_buffer_0 = aie.buffer(tile = ct, datatype = y_ty, name = f"y_0_{ct_row}_{ct_col}")
    y_buffer_1 = aie.buffer(tile = ct, datatype = y_ty, name = f"y_1_{ct_row}_{ct_col}")
    # The engine writes this RTP at a fixed address while the kernel runs.
    # FLM_DLL/detail/gemma4e_dflash/gemma4e_dflash_rtp.hpp:61-124 lists 61440
    # for all 32 cores, and rtp_expected/GEMMA4_E4B.txt is the same list.
    # The old build kept it there with --alloc-scheme=basic-sequential, which
    # upstream mlir-aie removed, and raising stack_size for main's Peano moved
    # it to 15040. Pin it.
    rtp_lm8_final_scale_address = 61440
    rtp_buffer = aie.buffer(tile = ct, datatype = rtp_ty, name = f"RTP_LM8_FINAL_SCALE_{ct_row}_{ct_col}", address = rtp_lm8_final_scale_address)
    
    x_prod_lock = aie.lock(ct, lock_id = 0, init = 1)
    x_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    w_prod_lock = aie.lock(ct, lock_id = 2, init = 2)
    w_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    y_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    y_cons_lock = aie.lock(ct, lock_id = 5, init = 0)
    
    # Upstream aiecc measures each core's stack itself and refuses a
    # stack_size that is too small. Main's Peano spills more registers than the
    # one the fork pinned, and every core here asked for 4288 bytes against the
    # old 4096. The number is the one aiecc printed.
    @aie.core(ct, stack_size = 4288)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            qmm(y_buffer_0, y_buffer_1, w_buffer_0, w_buffer_1, x_buffer, rtp_buffer)
    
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

def lm_head_memtile(tile: tile_with_location, mctx: mlir_context):

    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    x_ty     = mctx.x_ty    
    w_mem_ty = mctx.w_mem_ty
    y_mem_ty = mctx.y_mem_ty

    W_BLOCK_SIZE        = mctx.W_BLOCK_SIZE
    Q4NX_ROW_BLOCK_SIZE = mctx.Q4NX_ROW_BLOCK_SIZE
    Y_ELEMS = mctx.Y_ELEMS

    x_buffer   = aie.buffer(tile = mt, datatype = x_ty, name = f"x_{mt_row}_{mt_col}")
    w_buffer_0 = aie.buffer(tile = mt, datatype = w_mem_ty, name = f"w_0_{mt_row}_{mt_col}")
    w_buffer_1 = aie.buffer(tile = mt, datatype = w_mem_ty, name = f"w_1_{mt_row}_{mt_col}")
    y_buffer_0 = aie.buffer(tile = mt, datatype = y_mem_ty, name = f"y_0_{mt_row}_{mt_col}")
    y_buffer_1 = aie.buffer(tile = mt, datatype = y_mem_ty, name = f"y_1_{mt_row}_{mt_col}")

    x_prod_lock = aie.lock(mt, lock_id = 0, init = 1)
    x_cons_lock = aie.lock(mt, lock_id = 1, init = 0)
    w_prod_lock = aie.lock(mt, lock_id = 2, init = 2)
    w_cons_lock_0 = aie.lock(mt, lock_id = 3, init = 0)
    w_cons_lock_1 = aie.lock(mt, lock_id = 4, init = 0)
    w_cons_lock_2 = aie.lock(mt, lock_id = 5, init = 0)
    w_cons_lock_3 = aie.lock(mt, lock_id = 6, init = 0)
    y_prod_lock_0 = aie.lock(mt, lock_id = 7, init = 2)
    y_prod_lock_1 = aie.lock(mt, lock_id = 8, init = 0)
    y_prod_lock_2 = aie.lock(mt, lock_id = 9, init = 0)
    y_prod_lock_3 = aie.lock(mt, lock_id = 10, init = 0)
    y_cons_lock = aie.lock(mt, lock_id = 11, init = 0)
    
    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(x_prod_lock, 1)
            aie.dma_bd(x_buffer)
            lock_release(x_cons_lock, 1)
            aie.next_bd(block[1])
        
        with block[3]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest=block[4], chain=block[6])

        with block[4]:
            lock_acquire(x_cons_lock, 1)
            aie.dma_bd(x_buffer)
            lock_release(x_prod_lock, 1)
            aie.next_bd(block[4])
        
        with block[6]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest=block[7], chain=block[9])
        
        with block[7]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer_0)
            lock_release(w_cons_lock_0, 1)
            aie.next_bd(block[8])
        
        with block[8]:
            lock_acquire(w_prod_lock, 1)
            aie.dma_bd(w_buffer_1)
            lock_release(w_cons_lock_0, 1)
            aie.next_bd(block[7])
        
        with block[9]:
            s3 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 1, dest=block[10], chain=block[12])
        
        with block[10]:
            lock_acquire(w_cons_lock_0, 1)
            aie.dma_bd(w_buffer_0, offset = 0, transfer_len = W_BLOCK_SIZE)
            lock_release(w_cons_lock_1, 1)
            aie.next_bd(block[11])
        
        with block[11]:
            lock_acquire(w_cons_lock_0, 1)
            aie.dma_bd(w_buffer_1, offset = 0, transfer_len = W_BLOCK_SIZE)
            lock_release(w_cons_lock_1, 1)
            aie.next_bd(block[10])

        with block[12]:
            s4 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 2, dest=block[13], chain=block[15])
        
        with block[13]:
            lock_acquire(w_cons_lock_1, 1)
            aie.dma_bd(w_buffer_0, offset = W_BLOCK_SIZE, transfer_len = W_BLOCK_SIZE)
            lock_release(w_cons_lock_2, 1)
            aie.next_bd(block[14])
        
        with block[14]:
            lock_acquire(w_cons_lock_1, 1)
            aie.dma_bd(w_buffer_1, offset = W_BLOCK_SIZE, transfer_len = W_BLOCK_SIZE)
            lock_release(w_cons_lock_2, 1)
            aie.next_bd(block[13])
        
        with block[15]:
            s5 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 3, dest=block[16], chain=block[18])
        
        with block[16]:
            lock_acquire(w_cons_lock_2, 1)
            aie.dma_bd(w_buffer_0, offset = W_BLOCK_SIZE * 2, transfer_len = W_BLOCK_SIZE)
            lock_release(w_cons_lock_3, 1)
            aie.next_bd(block[17])
        
        with block[17]:
            lock_acquire(w_cons_lock_2, 1)
            aie.dma_bd(w_buffer_1, offset = W_BLOCK_SIZE * 2, transfer_len = W_BLOCK_SIZE)
            lock_release(w_cons_lock_3, 1)
            aie.next_bd(block[16])
        
        with block[18]:
            s6 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 4, dest=block[19], chain=block[21])

        with block[19]:
            lock_acquire(w_cons_lock_3, 1)
            aie.dma_bd(w_buffer_0, offset = W_BLOCK_SIZE * 3, transfer_len = W_BLOCK_SIZE)
            lock_release(w_prod_lock, 1)
            aie.next_bd(block[20])
        
        with block[20]:
            lock_acquire(w_cons_lock_3, 1)
            aie.dma_bd(w_buffer_1, offset = W_BLOCK_SIZE * 3, transfer_len = W_BLOCK_SIZE)
            lock_release(w_prod_lock, 1)
            aie.next_bd(block[19])
            
        with block[21]:
            s7 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 2, dest=block[22], chain=block[24])
        
        with block[22]:
            lock_acquire(y_prod_lock_0, 1)
            aie.dma_bd(y_buffer_0, offset = 0, transfer_len = Y_ELEMS)
            lock_release(y_prod_lock_1, 1)
            aie.next_bd(block[23])
            
        with block[23]:
            lock_acquire(y_prod_lock_0, 1)
            aie.dma_bd(y_buffer_1, offset = 0, transfer_len = Y_ELEMS)
            lock_release(y_prod_lock_1, 1)
            aie.next_bd(block[22])
        
        with block[24]:
            s8 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 3, dest=block[25], chain=block[27])
        
        with block[25]:
            lock_acquire(y_prod_lock_1, 1)
            aie.dma_bd(y_buffer_0, offset = Y_ELEMS, transfer_len = Y_ELEMS)
            lock_release(y_prod_lock_2, 1)
            aie.next_bd(block[26])
        
        with block[26]:
            lock_acquire(y_prod_lock_1, 1)
            aie.dma_bd(y_buffer_1, offset = Y_ELEMS, transfer_len = Y_ELEMS)
            lock_release(y_prod_lock_2, 1)
            aie.next_bd(block[25])
        
        with block[27]:
            s9 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 4, dest=block[28], chain=block[30])
        
        with block[28]:
            lock_acquire(y_prod_lock_2, 1)
            aie.dma_bd(y_buffer_0, offset = Y_ELEMS * 2, transfer_len = Y_ELEMS)
            lock_release(y_prod_lock_3, 1)
            aie.next_bd(block[29])
        
        with block[29]:
            lock_acquire(y_prod_lock_2, 1)
            aie.dma_bd(y_buffer_1, offset = Y_ELEMS * 2, transfer_len = Y_ELEMS)
            lock_release(y_prod_lock_3, 1)
            aie.next_bd(block[28])
        
        with block[30]:
            s10 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 5, dest=block[31], chain=block[33])
        
        with block[31]:
            lock_acquire(y_prod_lock_3, 1)
            aie.dma_bd(y_buffer_0, offset = Y_ELEMS * 3, transfer_len = Y_ELEMS)
            lock_release(y_cons_lock, 1)
            aie.next_bd(block[32])
        
        with block[32]:
            lock_acquire(y_prod_lock_3, 1)
            aie.dma_bd(y_buffer_1, offset = Y_ELEMS * 3, transfer_len = Y_ELEMS)
            lock_release(y_cons_lock, 1)
            aie.next_bd(block[31])
        
        with block[33]:
            s11 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 5, dest=block[34], chain=block[36])
        
        with block[34]:
            lock_acquire(y_cons_lock, 1)
            aie.dma_bd(y_buffer_0)
            lock_release(y_prod_lock_0, 1)
            aie.next_bd(block[35])
        
        with block[35]:
            lock_acquire(y_cons_lock, 1)
            aie.dma_bd(y_buffer_1)  
            lock_release(y_prod_lock_0, 1)
            aie.next_bd(block[34])

        with block[36]:
            aie.EndOp()


def lm_head_column(CTs: List[tile_with_location], MT: tile_with_location, IT: tile_with_location, XIT: tile_with_location, mctx: mlir_context):

    lm_head_memtile(MT, mctx)

    connect_dma(XIT, MT, 0, 0)
    connect_dma(IT, MT, 1, 1)

    for i, proj_core in enumerate(CTs):
        lm_head_tile(proj_core, mctx) 
        connect_dma(MT, proj_core, 0, 0)
        connect_dma(MT, proj_core, i + 1, 1)

        connect_dma(proj_core, MT, 0, i + 2)
    
    connect_dma(MT, IT, 5, 0)