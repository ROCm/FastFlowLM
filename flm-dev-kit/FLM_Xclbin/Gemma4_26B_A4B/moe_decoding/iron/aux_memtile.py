# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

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

from utils import dma_port, mlir_context, tile_with_location, lock_acquire, lock_release
from utils import connect_port
from utils import AIE_MT_IP

from constants import *
from iron.utils import comment_print

class aux_memtile(AIE_MT_IP):
    dtype = np.dtype[bfloat16]
    def __init__(self, tile: tile_with_location, ctx: mlir_context, model_config: ModelConfig):
        # aux mt stages the proj engine's up/gate (dense and routed) and routed
        # down outputs for GLU: (GLU_IN, pkt to_glu) -> GLU, MM2S 2. o_proj and
        # dense down go from the proj engine straight to rms.
        super().__init__(tile)
        self.model_config = model_config
        self.D = model_config.D
        self.intermediate_size = model_config.intermediate_size
        # A BD hands its piece on only when full, so the piece must divide every
        # amount that flows to the GLU in a call: dense up/gate 2 * dense, routed
        # up/gate 4 * 2 * I and routed down 4 * D per round. Half a GLU slice (256)
        # does.
        self.glu_slice_ty = np.ndarray[(model_config.glu_slice // 2,), self.dtype]
        for total in (2 * model_config.dense_size, 8 * self.intermediate_size, 4 * self.D):
            assert total % (model_config.glu_slice // 2) == 0

        self.glu_slice_prod_lock  = aie.lock(self.mt, lock_id = 4, init = 2)
        self.glu_slice_cons_lock  = aie.lock(self.mt, lock_id = 5, init = 0)

        self.glu_slice_buffer_0 = aie.buffer(tile = self.mt, datatype = self.glu_slice_ty, name = f"glu_slice_buffer_0_{self.mt_row}_{self.mt_col}")
        self.glu_slice_buffer_1 = aie.buffer(tile = self.mt, datatype = self.glu_slice_ty, name = f"glu_slice_buffer_1_{self.mt_row}_{self.mt_col}")

        self.__call__()

    def __call__(self):
        @aie.memtile_dma(self.mt)
        def memtile_dma_body(block):
            with block[0]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1, dest=block[1], chain=block[3])

            with block[1]:
                lock_acquire(self.glu_slice_prod_lock, 1)
                aie.dma_bd(self.glu_slice_buffer_0)
                lock_release(self.glu_slice_cons_lock, 1)
                aie.next_bd(block[2])

            with block[2]:
                lock_acquire(self.glu_slice_prod_lock, 1)
                aie.dma_bd(self.glu_slice_buffer_1)
                lock_release(self.glu_slice_cons_lock, 1)
                aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 2, dest = block[4], chain = block[6])

            with block[4]:
                lock_acquire(self.glu_slice_cons_lock, 1)
                aie.dma_bd(self.glu_slice_buffer_0)
                lock_release(self.glu_slice_prod_lock, 1)
                aie.next_bd(block[5])

            with block[5]:
                lock_acquire(self.glu_slice_cons_lock, 1)
                aie.dma_bd(self.glu_slice_buffer_1)
                lock_release(self.glu_slice_prod_lock, 1)
                aie.next_bd(block[4])

            with block[6]:
                aie.EndOp()

    @property
    def GLU_IN(self)->dma_port:
        return self.S2MM[1]

    @property
    def GLU_out(self) -> dma_port:
        return self.MM2S[2]
