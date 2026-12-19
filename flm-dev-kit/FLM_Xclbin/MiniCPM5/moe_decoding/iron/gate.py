# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys
import os
# Add the parent directory to the path so we can import iron as a package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.model_config import ModelConfig
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_

from utils import dma_port, mlir_context, tile_with_location, lock_acquire, lock_release, comment_print
from utils import AIE_CT_IP
from constants import proj_x_pkt_id


class gate_tile(AIE_CT_IP):
    """Attention output gate (adapted from Qwen3_6/qwen3_6_moe_decoding):
    o_in = attn_out * sigmoid(x @ W_gate).

    Gate_In gets the gate logits (DQ) straight from the proj engine (packet
    proj_pkt_id.to_gate), Attn_In the attention output (DQ) once, and Attn_Out
    sends the gated output to the proj engine's x input once per o_proj
    row-block round (packet proj_x_pkt_id.from_attn).
    """
    dtype = np.dtype[bfloat16]

    def __init__(self, ct: tile_with_location, ctx: mlir_context, model_config: ModelConfig, stack_size: int = 1024, link_with: str = "gate.o"):
        super().__init__(ct, stack_size = stack_size, link_with = link_with)
        comment_print(f"Initializing gate at ({self.ct_row}, {self.ct_col})")

        self.DQ = model_config.DQ
        self.D = model_config.D
        # o_proj takes its x once per row-block round of the 16 proj cores
        self.repeats = self.D // (model_config.q4nx_row_block_size * 16)
        self.gate_ty = np.ndarray[(self.DQ,), self.dtype]

        self.gate_buffer = ctx.buffer(tile = self.located_tile, dtype = self.gate_ty, name = f"gate_{self.ct_row}_{self.ct_col}")
        self.attn_out_buffer = ctx.buffer(tile = self.located_tile, dtype = self.gate_ty, name = f"attn_out_{self.ct_row}_{self.ct_col}")
        self.gated_attn_out_buffer = ctx.buffer(tile = self.located_tile, dtype = self.gate_ty, name = f"gated_attn_out_{self.ct_row}_{self.ct_col}")

        self.gate_prod_lock = aie.lock(self.ct, lock_id = 0, init = 1)
        self.gate_cons_lock = aie.lock(self.ct, lock_id = 1, init = 0)
        self.attn_out_prod_lock = aie.lock(self.ct, lock_id = 2, init = 1)
        self.attn_out_cons_lock = aie.lock(self.ct, lock_id = 3, init = 0)
        self.gated_attn_out_prod_lock = aie.lock(self.ct, lock_id = 4, init = self.repeats)
        self.gated_attn_out_cons_lock = aie.lock(self.ct, lock_id = 5, init = 0)

        self.gate = ctx.func(link_with[:-2], [self.gate_ty, self.gate_ty, self.gate_ty], link_with = link_with)

        self.__call__()

    def __call__(self):
        # Upstream mlir-aie: link_with moved from aie.core() to external_func().
        @aie.core(self.ct, stack_size = self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.gate(self.gated_attn_out_buffer, self.gate_buffer, self.attn_out_buffer)

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 0, dest = block[1], chain = block[2])
            with block[1]:
                lock_acquire(self.gate_prod_lock, 1)
                aie.dma_bd(self.gate_buffer)
                lock_release(self.gate_cons_lock, 1)
                aie.next_bd(block[1])

            with block[2]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel = 1, dest = block[3], chain = block[4])

            with block[3]:
                lock_acquire(self.attn_out_prod_lock, 1)
                aie.dma_bd(self.attn_out_buffer)
                lock_release(self.attn_out_cons_lock, 1)
                aie.next_bd(block[3])

            with block[4]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel = 0, dest = block[5], chain = block[6])

            with block[5]:
                lock_acquire(self.gated_attn_out_cons_lock, 1)
                aie.dma_bd_packet(0, proj_x_pkt_id.from_attn)
                aie.dma_bd(self.gated_attn_out_buffer)
                lock_release(self.gated_attn_out_prod_lock, 1)
                aie.next_bd(block[5])

            with block[6]:
                aie.EndOp()

    @property
    def Gate_In(self) -> dma_port:
        return self.S2MM[0]

    @property
    def Attn_In(self) -> dma_port:
        return self.S2MM[1]

    @property
    def Attn_Out(self) -> dma_port:
        return self.MM2S[0]
