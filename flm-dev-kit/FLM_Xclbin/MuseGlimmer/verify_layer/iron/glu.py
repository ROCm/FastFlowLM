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
from aie.helpers.dialects.ext.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace_events_enum import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from aie.dialects import memref
from typing import List
from utils import dma_port, mlir_context, tile_with_location, connect_dma, lock_acquire, lock_release
from utils import AIE_CT_IP, comment_print
from constants import *


class glu_tile(AIE_CT_IP):
    """SwiGLU on the fused up | gate projection: silu(gate) * up.

    Round in, half a round out. The projection engine assembles its y one round
    at a time -- 16 cores x q4nx_row_block_size rows = m_per_round (512) output
    rows for all L_TOKENS tokens, laid out [row block][token][row]. Muse's
    weight blob (shared with the 1-row decode layer) weaves up and gate 256 rows
    at a time, so row blocks 0..7 of a round are up and 8..15 are gate, and the
    kernel is a flat elementwise pass over the two halves of one round. The
    result keeps the permutation; the down phase's landing BD in the replay
    memtile un-permutes it.

    Buffers: two rounds in (ping/pong, 8 KiB each at L_TOKENS = 8) and two half
    rounds out (4 KiB each) -- 24 KiB. At L_TOKENS = 8 the whole hidden result
    is 312 KiB, so it leaves half a round at a time.
    """
    dtype = np.dtype[bfloat16]
    def __init__(self, ct: tile_with_location, ctx: mlir_context, model_config: ModelConfig, stack_size: int = 1024, link_with: str = "glu.o"):
        super().__init__(ct, stack_size = stack_size, link_with = link_with)

        self.intermediate_size = model_config.intermediate_size
        # 16 is a constant of 16 CTs in the projection engine; mirrors
        # M_PER_ROUND in kernels/aie_array_layout.h.
        self.m_per_round = model_config.q4nx_row_block_size * 16
        self.round_size = L_TOKENS * self.m_per_round
        self.round_ty = np.ndarray[(self.round_size,), self.dtype]
        # hid: the up half of a round, after the activation
        self.half_ty = np.ndarray[(self.round_size // 2,), self.dtype]
        self.D = model_config.D

        assert (2 * self.intermediate_size) % self.m_per_round == 0, \
            "up|gate must be whole rounds"
        self.rounds = 2 * self.intermediate_size // self.m_per_round
        comment_print(f"GLU tile at ({self.ct_row}, {self.ct_col}) with intermediate_size: {self.intermediate_size}, round: {self.round_size}, rounds: {self.rounds}")

        # double buffer, both sides
        self.x_buffer_0 = aie.buffer(tile = self.ct, datatype = self.round_ty, name = f"x_0_{self.ct_row}_{self.ct_col}")
        self.x_buffer_1 = aie.buffer(tile = self.ct, datatype = self.round_ty, name = f"x_1_{self.ct_row}_{self.ct_col}")

        self.hid_buffer_0 = aie.buffer(tile = self.ct, datatype = self.half_ty, name = f"hid_0_{self.ct_row}_{self.ct_col}")
        self.hid_buffer_1 = aie.buffer(tile = self.ct, datatype = self.half_ty, name = f"hid_1_{self.ct_row}_{self.ct_col}")

        # x_prod init 2: ping/pong, so the DMA can fill the next round while the
        # core works on this one.
        self.x_prod_lock = aie.lock(self.ct, lock_id = 0, init = 2)
        self.x_cons_lock = aie.lock(self.ct, lock_id = 1, init = 0)
        self.hid_prod_lock = aie.lock(self.ct, lock_id = 2, init = 2)
        self.hid_cons_lock = aie.lock(self.ct, lock_id = 3, init = 0)

        self.glu = aie.external_func("glu", [self.half_ty, self.half_ty, self.round_ty, self.round_ty])

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with = self.link_with, stack_size = self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.glu(self.hid_buffer_0, self.hid_buffer_1, self.x_buffer_0, self.x_buffer_1)

        @aie.mem(self.ct)
        def mem_body(block):
            s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest=block[1], chain=block[3])
            with block[1]:
                lock_acquire(self.x_prod_lock, 1)
                aie.dma_bd(self.x_buffer_0)
                lock_release(self.x_cons_lock, 1)
                aie.next_bd(block[2])

            with block[2]:
                lock_acquire(self.x_prod_lock, 1)
                aie.dma_bd(self.x_buffer_1)
                lock_release(self.x_cons_lock, 1)
                aie.next_bd(block[1])

            with block[3]:
                s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest = block[4], chain = block[6])

            # One round out per pair, into the replay tile's dedicated `down`
            # phase. A packet flow, and the id has to be its own: the gate tile
            # enters that tile's east slave port under to_out_proj and this
            # enters the same port, so two packets sharing one id and wanting
            # two different local DMAs is precisely what the arbiter allocator
            # cannot express.
            #
            # 2 * pairs rounds in and pairs rounds out are both even, so the two
            # chains come back to their first BD together at the end of every
            # invocation.
            with block[4]:
                lock_acquire(self.hid_cons_lock, 1)
                aie.dma_bd_packet(0, aux_to_proj_x_in_pkt_id.to_down_proj)
                aie.dma_bd(self.hid_buffer_0)
                lock_release(self.hid_prod_lock, 1)
                aie.next_bd(block[5])

            with block[5]:
                lock_acquire(self.hid_cons_lock, 1)
                aie.dma_bd_packet(0, aux_to_proj_x_in_pkt_id.to_down_proj)
                aie.dma_bd(self.hid_buffer_1)
                lock_release(self.hid_prod_lock, 1)
                aie.next_bd(block[4])

            with block[6]:
                aie.EndOp()

    @property
    def Up_Gate_in(self) -> dma_port:
        return self.S2MM[0]

    @property
    def Hid_out(self) -> dma_port:
        return self.MM2S[0]
