# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import sys
import os
from typing import Any
# Add the parent directory to the path so we can import iron as a package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.model_config import ModelConfig
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_
from constants import kv_out_pkt_id

from utils import mlir_context, tile_with_location, lock_acquire, lock_release, comment_print
from utils import AIE_CT_IP

class RoPE(AIE_CT_IP):
    dtype = np.dtype[bfloat16]
    
    def __init__(self, tile: tile_with_location, ctx: mlir_context, model_config: ModelConfig, stack_size: int = 1024, link_with: str = "rope.o"):
        super().__init__(tile, stack_size = stack_size, link_with = link_with)
        comment_print(f"Initializing RoPE at ({self.ct_row}, {self.ct_col})")
        self.model_config = model_config
        self.DQ = model_config.DQ
        self.DK = model_config.DK
        self.DV = model_config.DV
        q_heads_per_group = model_config.num_heads // model_config.num_kv_heads
        self.DQ_PADDED = (q_heads_per_group + model_config.q_heads_padding - 1) // model_config.q_heads_padding * model_config.q_heads_padding * model_config.num_kv_heads * model_config.head_dim
        # The QKV projection is streamed in two chunks: K|V first, then Q, so the
        # KV cache write can start while the (much larger) Q projection is still
        # being produced.  Both chunks arrive on the same S2MM channel and take
        # turns on the two input buffers.
        self.kv_in_ty = np.ndarray[(self.DK + self.DV,), self.dtype]
        self.q_in_ty = np.ndarray[(self.DQ,), self.dtype]
        comment_print(f"DQ: {self.DQ}, DK: {self.DK}, DV: {self.DV}, DQ_PADDED: {self.DQ_PADDED}")
        # Learned sinks (kernels/model_spec.h SINK_LANES): 16 per attention CU,
        # appended to q for attn_qk and carried in rope_w after the q/k norms.
        self.sinks_size = 4 * 16 if model_config.has_sinks else 0
        self.q_ty = np.ndarray[(self.DQ_PADDED + self.sinks_size,), self.dtype]
        self.k_ty = np.ndarray[(self.DK,), self.dtype]
        self.v_ty = np.ndarray[(self.DV,), self.dtype]
        rope_size = model_config.DH
        
        if model_config.has_qk_norm:
            rope_size += model_config.DH * 2
        if model_config.has_attn_bias:
            rope_size += (model_config.DQ + model_config.DK + model_config.DV)
        rope_size += self.sinks_size

        self.rope_ty = np.ndarray[(rope_size,), self.dtype]

        comment_print(f"\tRoPE DQ: {self.DQ}, DK: {self.DK}, DV: {self.DV}, DQ_PADDED: {self.DQ_PADDED}, rope_size: {rope_size}")

        self.kv_in_buffer = ctx.buffer(tile = self.located_tile, dtype = self.kv_in_ty, name = f"kv_in_buffer_{self.ct_row}_{self.ct_col}")
        self.q_in_buffer = ctx.buffer(tile = self.located_tile, dtype = self.q_in_ty, name = f"q_in_buffer_{self.ct_row}_{self.ct_col}")
        self.q_buffer = ctx.buffer(tile = self.located_tile, dtype = self.q_ty, name = f"q_buffer_{self.ct_row}_{self.ct_col}")
        self.k_buffer = ctx.buffer(tile = self.located_tile, dtype = self.k_ty, name = f"k_buffer_{self.ct_row}_{self.ct_col}")
        self.v_buffer = ctx.buffer(tile = self.located_tile, dtype = self.v_ty, name = f"v_buffer_{self.ct_row}_{self.ct_col}")
        self.rope_buffer = ctx.buffer(tile = self.located_tile, dtype = self.rope_ty,  name = f"rope_buffer_{self.ct_row}_{self.ct_col}")
        self.qkv_prod_lock = aie.lock(self.ct, lock_id = 0, init = 2) # kv_in + q_in
        self.qkv_cons_lock = aie.lock(self.ct, lock_id = 1, init = 0)
        self.q_prod_lock = aie.lock(self.ct, lock_id = 2, init = 1)
        self.q_cons_lock = aie.lock(self.ct, lock_id = 3, init = 0)
        self.k_prod_lock = aie.lock(self.ct, lock_id = 4, init = 2)
        self.k_cons_lock = aie.lock(self.ct, lock_id = 5, init = 0)
        self.v_prod_lock = aie.lock(self.ct, lock_id = 6, init = 2)
        self.v_cons_lock = aie.lock(self.ct, lock_id = 7, init = 0)
        self.rope_prod_lock = aie.lock(self.ct, lock_id = 8, init = 1)
        self.rope_cons_lock = aie.lock(self.ct, lock_id = 9, init = 0)

        self.rope = ctx.func(link_with[:-2], [self.q_ty, self.k_ty, self.v_ty, self.q_in_ty, self.kv_in_ty, self.rope_ty], link_with = self.link_with) # sometimes rope_phi4.o

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, stack_size = self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.rope(self.q_buffer, self.k_buffer, self.v_buffer, self.q_in_buffer, self.kv_in_buffer, self.rope_buffer)

        @aie.mem(self.ct)
        def mem_dma_body(block):
            s0 = aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest = block[1], chain = block[2])

            with block[1]:
                lock_acquire(self.qkv_prod_lock, 1)
                aie.dma_bd(self.kv_in_buffer)
                lock_release(self.qkv_cons_lock, 1)
                aie.next_bd(block[12])

            with block[12]:
                lock_acquire(self.qkv_prod_lock, 1)
                aie.dma_bd(self.q_in_buffer)
                lock_release(self.qkv_cons_lock, 1)
                aie.next_bd(block[1])

            with block[2]:
                s1 = aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest = block[3], chain = block[4])

            with block[3]:
                lock_acquire(self.q_cons_lock, 1)
                aie.dma_bd(self.q_buffer)
                lock_release(self.q_prod_lock, 1)
                aie.next_bd(block[3])

            with block[4]:
                s2 = aie.dma_start(aie.DMAChannelDir.MM2S, 1, dest = block[5], chain = block[9])

            with block[5]:
                lock_acquire(self.k_cons_lock, 1)
                aie.dma_bd_packet(0, kv_out_pkt_id.to_it0)
                aie.dma_bd(self.k_buffer, offset = 0, transfer_len = self.DV // 2)
                lock_release(self.k_prod_lock, 1)
                aie.next_bd(block[6])

            with block[6]:
                lock_acquire(self.v_cons_lock, 1)
                aie.dma_bd_packet(0, kv_out_pkt_id.to_it7)
                aie.dma_bd(self.v_buffer, offset = 0, transfer_len = self.DV // 2)
                lock_release(self.v_prod_lock, 1)
                aie.next_bd(block[7])

            with block[7]:
                lock_acquire(self.k_cons_lock, 1)
                aie.dma_bd_packet(0, kv_out_pkt_id.to_it0)
                aie.dma_bd(self.k_buffer, offset = self.DV // 2, transfer_len = self.DV // 2)
                lock_release(self.k_prod_lock, 1)
                aie.next_bd(block[8])

            with block[8]:
                lock_acquire(self.v_cons_lock, 1)
                aie.dma_bd_packet(0, kv_out_pkt_id.to_it7)
                aie.dma_bd(self.v_buffer, offset = self.DV // 2, transfer_len = self.DV // 2)
                lock_release(self.v_prod_lock, 1)
                aie.next_bd(block[5])

            with block[9]:
                s3 = aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest = block[10], chain = block[11])

            with block[10]:
                lock_acquire(self.rope_prod_lock, 1)
                aie.dma_bd(self.rope_buffer)
                lock_release(self.rope_cons_lock, 1)
                aie.next_bd(block[10])

            with block[11]:
                aie.EndOp()

    @property
    def QKV_in(self):
        return self.S2MM[0]
    
    @property
    def ROPE_in(self):
        return self.S2MM[1]
    
    @property
    def Q_out(self):
        return self.MM2S[0]
    
    @property
    def KV_out(self):
        return self.MM2S[1]