# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import sys
import os
from typing import Any, List
# Add the parent directory to the path so we can import iron as a package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.model_config import ModelConfig
from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
import aie.dialects.aiex as aiex
from aie.helpers.dialects.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace.events import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace.events import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from aie.dialects import memref

from utils import dma_port, mlir_context, tile_with_location, lock_acquire, lock_release
from utils import connect_port
from utils import AIE_MT_IP

from constants import *
from iron.utils import comment_print

class linear_aux_memtile(AIE_MT_IP):
    dtype = np.dtype[bfloat16]
    def __init__(self, tile: tile_with_location, ctx: mlir_context, model_config: ModelConfig):
        # for all linear layer weight transitions
        # PW_in -> ab_tile -> W_in, S2MM[0] -> MM2S[0]

        # Conv weights: W_in -> conv_core, S2MM[1] -> MM2S[1]
        # Delta_net_norm -> delta_net_norm -> S2MM[1] -> MM2S[2]
        # A and dt_bias for alpha_beta, -> send to conv tile X_in, append to the X_in

        # Weight order
        # | 8192 * 4 conv weights | 128 delta_net_norm weights | alpha_beta weights |

        # for pipelines, all DMA are seperated into 4 partials (ping-ponged, 4 * 4 = 16 bds, plenty)
        super().__init__(tile)
        self.model_config = model_config
        self.CONV_WIDTH = model_config.linear_DQ + model_config.linear_DK + model_config.linear_DV
        comment_print(f"Linear DQ: {model_config.linear_DQ}")
        comment_print(f"Linear DK: {model_config.linear_DK}")
        comment_print(f"Linear DV: {model_config.linear_DV}")
        self.DH = model_config.linear_v_head_dim
        self.CONV_SIZE  = model_config.linear_conv_kernel_size
        self.delta_net_norm_size = model_config.linear_v_head_dim
        self.alpha_beta_size = model_config.linear_num_heads_padded * 2 * 2 # first x2 is alpha and beta, second x2 is for using bf16 to store fp32
        self.hiddens_states_size = model_config.B * model_config.hidden_size  # b2: every sequence's normed row
        self.ab_proj_w_size = model_config.AB_W_BLOCK_SIZE # Q8_0, two blocks

        self.B = model_config.B
        self.conv_wx_ty = np.ndarray[(2 * self.CONV_SIZE, self.CONV_WIDTH), self.dtype]
        if self.B > 1:
            # b2: one window per sequence (3 old rows + the new row, CONV_SIZE x CONV_WIDTH each), then the weights once
            self.window = self.CONV_SIZE * self.CONV_WIDTH
            # Seen as int32 (2 bf16 per word): upstream checks strides in elements
            # (max 131072), and the window stride for B = 8 is 196608 bf16. Only
            # DMAs touch this buffer, so the bytes and addresses stay the same.
            self.conv_wx_ty = np.ndarray[((self.B + 1) * self.window // 2,), np.dtype[np.int32]]
        comment_print(f"Conv weight ty: {self.conv_wx_ty}")
        self.delta_norm_w_ty = np.ndarray[(self.delta_net_norm_size,), self.dtype]
        comment_print(f"delta_norm_ty: {self.delta_norm_w_ty}")
        self.alpha_beta_ty = np.ndarray[(self.alpha_beta_size,), self.dtype]
        self.hiddens_states_ty = np.ndarray[(self.hiddens_states_size,), self.dtype]
        self.ab_proj_w_ty = np.ndarray[(self.ab_proj_w_size,), self.dtype]

        self.conv_wx_buffer = aie.buffer(tile = self.mt, datatype = self.conv_wx_ty, name = f"mt_conv_wx_buffer_{self.mt_row}_{self.mt_col}")
        self.delta_norm_buffer = aie.buffer(tile = self.mt, datatype = self.delta_norm_w_ty, name = f"delta_norm_buffer_{self.mt_row}_{self.mt_col}")
        self.alpha_beta_buffer = aie.buffer(tile = self.mt, datatype = self.alpha_beta_ty, name = f"alpha_beta_buffer_{self.mt_row}_{self.mt_col}")
        self.hiddens_states_buffer = aie.buffer(tile = self.mt, datatype = self.hiddens_states_ty, name = f"hiddens_states_buffer_{self.mt_row}_{self.mt_col}")
        self.ab_proj_w_buffer_0 = aie.buffer(tile = self.mt, datatype = self.ab_proj_w_ty, name = f"ab_proj_w_buffer_0_{self.mt_row}_{self.mt_col}")
        self.ab_proj_w_buffer_1 = aie.buffer(tile = self.mt, datatype = self.ab_proj_w_ty, name = f"ab_proj_w_buffer_1_{self.mt_row}_{self.mt_col}")


        self.conv_w_prod_lock = aie.lock(self.mt, lock_id = 0, init = 1)
        self.conv_w_cons_lock = aie.lock(self.mt, lock_id = 1, init = 0)
        self.delta_norm_prod_lock = aie.lock(self.mt, lock_id = 2, init = 1)
        self.delta_norm_cons_lock = aie.lock(self.mt, lock_id = 3, init = 0)
        self.alpha_beta_buffer_prod_lock = aie.lock(self.mt, lock_id = 4, init = 1)
        self.alpha_beta_buffer_cons_lock = aie.lock(self.mt, lock_id = 5, init = 0)

        self.ab_proj_prod_lock = aie.lock(self.mt, lock_id = 6, init = 2)
        self.ab_proj_cons_lock = aie.lock(self.mt, lock_id = 7, init = 0)

        self.hidden_states_prod_lock = aie.lock(self.mt, lock_id = 8, init = 1)
        self.hidden_states_cons_lock = aie.lock(self.mt, lock_id = 9, init = 0)

        self.conv_old_qkv_prod_lock = aie.lock(self.mt, lock_id = 10, init = 0)
        self.conv_new_qkv_prod_lock = aie.lock(self.mt, lock_id = 11, init = 0)
        self.conv_all_qkvw_cons_lock = aie.lock(self.mt, lock_id = 12, init = 0)

        self.conv_new_cache_out_cons_lock = aie.lock(self.mt, lock_id = 13, init = 0)
        if self.B > 1:
            self.window_relay_lock = aie.lock(self.mt, lock_id = 14, init = 0)

        self.__call__()

    def __call__(self):
        if self.B > 1:
            self._call_rows()
            return
        @aie.memtile_dma(self.mt)
        def memtile_dma_body(block):
            with block[0]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest = block[1], chain = block[3])

            with block[1]:
                lock_acquire(self.ab_proj_prod_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_0)
                lock_release(self.ab_proj_cons_lock, 1)
                aie.next_bd(block[2])

            with block[2]:
                lock_acquire(self.ab_proj_prod_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_1)
                lock_release(self.ab_proj_cons_lock, 1)
                aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest = block[4], chain = block[6])

            with block[4]:
                lock_acquire(self.ab_proj_cons_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_0)
                lock_release(self.ab_proj_prod_lock, 1)
                aie.next_bd(block[5])

            with block[5]:
                lock_acquire(self.ab_proj_cons_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_1)
                lock_release(self.ab_proj_prod_lock, 1)
                aie.next_bd(block[4])

            with block[6]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest = block[7], chain = block[10])

            with block[7]:
                lock_acquire(self.conv_w_prod_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = self.CONV_WIDTH, transfer_len = self.CONV_WIDTH * self.CONV_SIZE, sizes = [self.CONV_SIZE, 16, self.CONV_WIDTH // 16], strides = [self.CONV_WIDTH * 2, self.CONV_WIDTH // 16, 1])
                lock_release(self.conv_old_qkv_prod_lock, 1)
                aie.next_bd(block[8])

            with block[8]:
                lock_acquire(self.delta_norm_prod_lock, 1)
                aie.dma_bd(self.delta_norm_buffer)
                lock_release(self.delta_norm_cons_lock, 1)
                aie.next_bd(block[9])

            with block[9]:
                lock_acquire(self.alpha_beta_buffer_prod_lock, 1)
                aie.dma_bd(self.alpha_beta_buffer)
                lock_release(self.alpha_beta_buffer_cons_lock, 1)
                aie.next_bd(block[100])
            
            with block[100]:
                lock_acquire(self.conv_old_qkv_prod_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = 0, transfer_len = (self.CONV_SIZE - 1) * self.CONV_WIDTH, sizes = [self.CONV_SIZE - 1, 16, self.CONV_WIDTH // 16], strides = [self.CONV_WIDTH * 2, self.CONV_WIDTH // 16, 1])
                lock_release(self.conv_new_qkv_prod_lock, 1)
                aie.next_bd(block[7])

            with block[10]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 1, dest = block[11], chain = block[12])

            with block[11]:
                lock_acquire(self.conv_all_qkvw_cons_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = 0, transfer_len = 2 * self.CONV_WIDTH * self.CONV_SIZE, sizes = [self.CONV_WIDTH // self.DH, 2 * self.CONV_SIZE, self.DH], strides = [self.DH, self.CONV_WIDTH, 1])
                lock_release(self.conv_new_cache_out_cons_lock, 1)
                aie.next_bd(block[11])

            with block[12]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 2, dest = block[13], chain = block[14])

            with block[13]:
                lock_acquire(self.delta_norm_cons_lock, 1)
                aie.dma_bd(self.delta_norm_buffer)
                lock_release(self.delta_norm_prod_lock, 1)
                aie.next_bd(block[13])

            with block[14]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 2, dest = block[15], chain = block[16])

            with block[15]:
                lock_acquire(self.hidden_states_prod_lock, 1)
                aie.dma_bd(self.hiddens_states_buffer)
                lock_release(self.hidden_states_cons_lock, 1)
                aie.next_bd(block[15])

            
            with block[16]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 3, dest = block[17], chain = block[19])

            with block[17]:
                lock_acquire(self.hidden_states_cons_lock, 1)
                aie.dma_bd(self.hiddens_states_buffer)
                lock_release(self.hidden_states_prod_lock, 1)
                aie.next_bd(block[18])

            with block[18]:
                lock_acquire(self.alpha_beta_buffer_cons_lock, 1)
                aie.dma_bd(self.alpha_beta_buffer)
                lock_release(self.alpha_beta_buffer_prod_lock, 1)
                aie.next_bd(block[17])
            
            with block[19]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 3, dest = block[20], chain = block[21])

            with block[20]:
                lock_acquire(self.conv_new_qkv_prod_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = (2 * (self.CONV_SIZE - 1) * self.CONV_WIDTH), transfer_len = self.CONV_WIDTH)
                lock_release(self.conv_all_qkvw_cons_lock, 1)
                aie.next_bd(block[20])

            with block[21]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 4, dest = block[22], chain = block[400])

            with block[22]:
                lock_acquire(self.conv_new_cache_out_cons_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = 2 * self.CONV_WIDTH, transfer_len = (self.CONV_SIZE - 1) * self.CONV_WIDTH, sizes = [3, 16, self.CONV_WIDTH // 16], strides = [self.CONV_WIDTH * 2, self.CONV_WIDTH // 16, 1])
                lock_release(self.conv_w_prod_lock, 1)
                aie.next_bd(block[22])

            with block[400]:
                aie.EndOp()

    def _call_rows(self):
        """b2 (B > 1): same lock chain as __call__, windows per sequence. R = one projection round (512 values)."""
        # conv_wx_buffer is int32 here, so W, S, R and DH count 32-bit words (2 bf16 each)
        W = self.CONV_WIDTH // 2
        S = self.window // 2
        B = self.B
        R = 512 // 2
        DH = self.DH // 2
        @aie.memtile_dma(self.mt)
        def memtile_dma_body(block):
            with block[0]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest = block[1], chain = block[3])
            with block[1]:
                lock_acquire(self.ab_proj_prod_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_0)
                lock_release(self.ab_proj_cons_lock, 1)
                aie.next_bd(block[2])
            with block[2]:
                lock_acquire(self.ab_proj_prod_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_1)
                lock_release(self.ab_proj_cons_lock, 1)
                aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest = block[4], chain = block[6])
            with block[4]:
                lock_acquire(self.ab_proj_cons_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_0)
                lock_release(self.ab_proj_prod_lock, 1)
                aie.next_bd(block[5])
            with block[5]:
                lock_acquire(self.ab_proj_cons_lock, 1)
                aie.dma_bd(self.ab_proj_w_buffer_1)
                lock_release(self.ab_proj_prod_lock, 1)
                aie.next_bd(block[4])

            # weights (once, after the windows) -> delta norm weight -> A / dt bias -> old rows of every window
            with block[6]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest = block[7], chain = block[10])
            with block[7]:
                lock_acquire(self.conv_w_prod_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = B * S, transfer_len = S)
                lock_release(self.conv_old_qkv_prod_lock, 1)
                aie.next_bd(block[8])
            with block[8]:
                lock_acquire(self.delta_norm_prod_lock, 1)
                aie.dma_bd(self.delta_norm_buffer)
                lock_release(self.delta_norm_cons_lock, 1)
                aie.next_bd(block[9])
            with block[9]:
                lock_acquire(self.alpha_beta_buffer_prod_lock, 1)
                aie.dma_bd(self.alpha_beta_buffer)
                lock_release(self.alpha_beta_buffer_cons_lock, 1)
                aie.next_bd(block[100])
            with block[100]:
                lock_acquire(self.conv_old_qkv_prod_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = 0, transfer_len = B * (S - W),
                           sizes = [B, (S - W) // R, R], strides = [S, R, 1])
                lock_release(self.conv_new_qkv_prod_lock, 1)
                aie.next_bd(block[7])

            # per sequence: for every head slice, window row k then weight row k (the conv core's wx layout)
            with block[10]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 1, dest = block[200], chain = block[12])
            for b in range(B):
                with block[200 + b]:
                    lock_acquire(self.conv_all_qkvw_cons_lock if b == 0 else self.window_relay_lock, 1)
                    aie.dma_bd(self.conv_wx_buffer, offset = b * S, transfer_len = 2 * S,
                               sizes = [W // DH, self.CONV_SIZE, 2, DH], strides = [DH, W, (B - b) * S, 1])
                    lock_release(self.conv_new_cache_out_cons_lock if b == B - 1 else self.window_relay_lock, 1)
                    aie.next_bd(block[200 + (b + 1) % B])

            with block[12]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 2, dest = block[13], chain = block[14])
            with block[13]:
                lock_acquire(self.delta_norm_cons_lock, 1)
                aie.dma_bd(self.delta_norm_buffer)
                lock_release(self.delta_norm_prod_lock, 1)
                aie.next_bd(block[13])

            with block[14]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 2, dest = block[15], chain = block[16])
            with block[15]:
                lock_acquire(self.hidden_states_prod_lock, 1)
                aie.dma_bd(self.hiddens_states_buffer)
                lock_release(self.hidden_states_cons_lock, 1)
                aie.next_bd(block[15])

            with block[16]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 3, dest = block[17], chain = block[19])
            with block[17]:
                lock_acquire(self.hidden_states_cons_lock, 1)
                aie.dma_bd(self.hiddens_states_buffer)
                lock_release(self.hidden_states_prod_lock, 1)
                aie.next_bd(block[18])
            with block[18]:
                lock_acquire(self.alpha_beta_buffer_cons_lock, 1)
                aie.dma_bd(self.alpha_beta_buffer)
                lock_release(self.alpha_beta_buffer_prod_lock, 1)
                aie.next_bd(block[17])

            # the new qkv rows arrive as [round][sequence][512]: each lands in its sequence's window row 3
            with block[19]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 3, dest = block[20], chain = block[21])
            with block[20]:
                lock_acquire(self.conv_new_qkv_prod_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = S - W, transfer_len = B * W,
                           sizes = [W // R, B, R], strides = [R, S, 1])
                lock_release(self.conv_all_qkvw_cons_lock, 1)
                aie.next_bd(block[20])

            # new caches: rows 1..3 of every window, one sequence after another
            with block[21]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 4, dest = block[22], chain = block[400])
            with block[22]:
                lock_acquire(self.conv_new_cache_out_cons_lock, 1)
                aie.dma_bd(self.conv_wx_buffer, offset = W, transfer_len = B * (S - W),
                           sizes = [B, (S - W) // R, R], strides = [S, R, 1])
                lock_release(self.conv_w_prod_lock, 1)
                aie.next_bd(block[22])

            with block[400]:
                aie.EndOp()

    @property
    def AB_PROJ_W_in(self) -> dma_port:
        return self.S2MM[0]

    @property
    def W_in(self) -> dma_port:
        return self.S2MM[1]
    
    @property
    def X_in(self) -> dma_port:
        return self.S2MM[2]

    @property
    def QKV_in(self) -> dma_port:
        return self.S2MM[3]
    
    @property
    def AB_PROJ_W_out(self) -> dma_port:
        return self.MM2S[0]
    
    @property
    def CONV_W_out(self) -> dma_port:
        return self.MM2S[1]  
        
    @property
    def DELTA_NORM_W_out(self) -> dma_port:
        return self.MM2S[2]  

    @property
    def HIDDEN_STATES_AB_BIAS_out(self) -> dma_port:
        return self.MM2S[3]
    

    @property
    def NEW_CACHE_out(self) -> dma_port:
        return self.MM2S[4]