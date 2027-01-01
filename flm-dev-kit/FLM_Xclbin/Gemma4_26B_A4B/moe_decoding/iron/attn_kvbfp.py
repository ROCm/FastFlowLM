# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys
import os
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.model_config import ModelConfig
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_

from utils import (
    AIE_CT_IP,
    ShimTile,
    comment_print,
    connect_port,
    mlir_context,
    tile_with_location,
)
from kv_memtile import kv_memtile


KVBFP_BLOCK_BYTES = 8 * (512 + 8) * 2  # 8320 bytes per 8-token kvbfp block


class kvbfp_south_tile(AIE_CT_IP):
    def __init__(
        self,
        tile: tile_with_location,
        ctx: mlir_context,
        model_config: ModelConfig,
        stack_size: int = 4096,
        link_with: str = "attn_kvbfp.o",
    ):
        super().__init__(tile, stack_size=stack_size, link_with=link_with)
        self.DH = model_config.DH
        self.BH = model_config.num_heads // model_config.num_kv_heads  # 8
        self.BC = self.DH // 8

        self.q_ty = np.ndarray[(self.BH * self.DH,), np.dtype[bfloat16]]
        self.kv_ty = np.ndarray[(KVBFP_BLOCK_BYTES,), np.dtype[np.uint8]]
        self.qa_ty = np.ndarray[(self.BC * 72,), np.dtype[np.uint8]]
        self.st_ty = np.ndarray[(32 + self.BC * 8 * self.BH,), np.dtype[np.float32]]
        self.RTP_ty = ctx.data_tys["RTP_ty"]

        self.fn = ctx.func(
            "attn_kvbfp_south",
            [self.q_ty, self.kv_ty, self.kv_ty, self.qa_ty, self.st_ty, self.RTP_ty],
        )

        self.q_buf = ctx.buffer(
            tile=self.located_tile,
            dtype=self.q_ty,
            name=f"kvbfp_q_{self.ct_row}_{self.ct_col}",
        )
        self.kv_0 = ctx.buffer(
            tile=self.located_tile,
            dtype=self.kv_ty,
            name=f"kvbfp_kv0_{self.ct_row}_{self.ct_col}",
        )
        self.kv_1 = ctx.buffer(
            tile=self.located_tile,
            dtype=self.kv_ty,
            name=f"kvbfp_kv1_{self.ct_row}_{self.ct_col}",
        )
        self.qa_shared = ctx.buffer(
            tile=self.located_tile,
            dtype=self.qa_ty,
            name=f"kvbfp_qa_{self.ct_row}_{self.ct_col}",
        )
        self.st_shared = ctx.buffer(
            tile=self.located_tile,
            dtype=self.st_ty,
            name=f"kvbfp_st_{self.ct_row}_{self.ct_col}",
        )
        self.L_buffer = ctx.buffer(
            f"RTP_L_attn_kvbfp_core_{self.ct_row}_{self.ct_col}",
            self.located_tile,
            self.RTP_ty,
            use_write_rtp=True,
        )

        self.q_prod_lock = aie.lock(self.ct, lock_id=0, init=1)
        self.q_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
        self.kv_prod_lock = aie.lock(self.ct, lock_id=2, init=2)
        self.kv_cons_lock = aie.lock(self.ct, lock_id=3, init=0)
        self.qa_prod_lock = aie.lock(self.ct, lock_id=4, init=1)
        self.qa_cons_lock = aie.lock(self.ct, lock_id=5, init=0)
        self.st_prod_lock = aie.lock(self.ct, lock_id=6, init=1)
        self.st_cons_lock = aie.lock(self.ct, lock_id=7, init=0)

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(
                    self.q_buf,
                    self.kv_0,
                    self.kv_1,
                    self.qa_shared,
                    self.st_shared,
                    self.L_buffer,
                )

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(
                channel_dir=aie.DMAChannelDir.S2MM,
                channel_index=0,
                dest=block[1],
                chain=block[2],
            )
            with block[1]:
                aie.use_lock(self.q_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.q_buf)
                aie.use_lock(self.q_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])

            with block[2]:
                aie.dma_start(
                    channel_dir=aie.DMAChannelDir.S2MM,
                    channel_index=1,
                    dest=block[3],
                    chain=block[5],
                )
            with block[3]:
                aie.use_lock(self.kv_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.kv_0)
                aie.use_lock(self.kv_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[4]:
                aie.use_lock(self.kv_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.kv_1)
                aie.use_lock(self.kv_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[3])
            with block[5]:
                aie.EndOp()

    @property
    def Q_in(self):
        return self.S2MM[0]

    @property
    def KV_in(self):
        return self.S2MM[1]


class kvbfp_north_tile(AIE_CT_IP):
    def __init__(
        self,
        tile: tile_with_location,
        south: kvbfp_south_tile,
        ctx: mlir_context,
        model_config: ModelConfig,
        stack_size: int = 4096,
        link_with: str = "attn_kvbfp.o",
    ):
        super().__init__(tile, stack_size=stack_size, link_with=link_with)
        self.DH = model_config.DH
        self.BH = model_config.num_heads // model_config.num_kv_heads  # 8
        self.O_REPEATS = model_config.D_PAD // (model_config.q4nx_row_block_size * 16)

        self.kv_ty = south.kv_ty
        self.qa_ty = south.qa_ty
        self.st_ty = south.st_ty
        self.o_ty = np.ndarray[(self.BH * self.DH,), np.dtype[bfloat16]]
        self.RTP_ty = ctx.data_tys["RTP_ty"]
        self.south = south

        self.kv_0 = ctx.buffer(
            tile=self.located_tile,
            dtype=self.kv_ty,
            name=f"kvbfp_kv0_{self.ct_row}_{self.ct_col}",
        )
        self.kv_1 = ctx.buffer(
            tile=self.located_tile,
            dtype=self.kv_ty,
            name=f"kvbfp_kv1_{self.ct_row}_{self.ct_col}",
        )
        self.state_buf = ctx.buffer(
            tile=self.located_tile,
            dtype=self.st_ty,
            name=f"kvbfp_state_{self.ct_row}_{self.ct_col}",
        )
        self.o_buf = ctx.buffer(
            tile=self.located_tile,
            dtype=self.o_ty,
            name=f"kvbfp_o_{self.ct_row}_{self.ct_col}",
        )
        self.L_buffer = ctx.buffer(
            f"RTP_L_attn_kvbfp_core_{self.ct_row}_{self.ct_col}",
            self.located_tile,
            self.RTP_ty,
            use_write_rtp=True,
        )

        self.fn = ctx.func(
            "attn_kvbfp_north",
            [
                self.kv_ty,
                self.kv_ty,
                self.qa_ty,
                self.st_ty,
                self.st_ty,
                self.o_ty,
                self.RTP_ty,
            ],
        )

        self.o_prod_lock = aie.lock(self.ct, lock_id=0, init=self.O_REPEATS)
        self.o_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
        self.kv_prod_lock = aie.lock(self.ct, lock_id=2, init=2)
        self.kv_cons_lock = aie.lock(self.ct, lock_id=3, init=0)

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(
                    self.kv_0,
                    self.kv_1,
                    self.south.qa_shared,
                    self.south.st_shared,
                    self.state_buf,
                    self.o_buf,
                    self.L_buffer,
                )

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(
                channel_dir=aie.DMAChannelDir.S2MM,
                channel_index=1,
                dest=block[1],
                chain=block[3],
            )
            with block[1]:
                aie.use_lock(self.kv_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.kv_0)
                aie.use_lock(self.kv_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[2])
            with block[2]:
                aie.use_lock(self.kv_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.kv_1)
                aie.use_lock(self.kv_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(
                    channel_dir=aie.DMAChannelDir.MM2S,
                    channel_index=0,
                    dest=block[4],
                    chain=block[5],
                )
            with block[4]:
                aie.use_lock(self.o_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.o_buf)
                aie.use_lock(self.o_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[5]:
                aie.EndOp()

    @property
    def KV_in(self):
        return self.S2MM[1]

    @property
    def O_out(self):
        return self.MM2S[0]


class attn_kvbfp_column:
    """Four-core, four-shim-channel fused kvbfp global attention for Gemma4 26B-A4B.

    Pair 0 (CT[0][2] south + CT[1][2] north) handles KV head 0 (Q heads 0..7) on IT[2] MM2S[0,1].
    Pair 1 (CT[2][2] south + CT[3][2] north) handles KV head 1 (Q heads 8..15) on IT[4] MM2S[0,1].
    """

    def __init__(
        self,
        south_tiles: List[tile_with_location],
        north_tiles: List[tile_with_location],
        memtiles: List[kv_memtile],
        shim_tile: ShimTile,
        shim_tile_1: ShimTile,
        model_config: ModelConfig,
        ctx: mlir_context,
        stack_size: int = 4096,
        link_with: str = "attn_kvbfp.o",
    ):
        comment_print("Initializing attn_kvbfp_column (2 independent south+north pairs)")
        assert model_config.num_kv_heads == 2 and model_config.num_heads == 16
        self.south0 = kvbfp_south_tile(south_tiles[0], ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.north0 = kvbfp_north_tile(north_tiles[0], self.south0, ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.south1 = kvbfp_south_tile(south_tiles[1], ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.north1 = kvbfp_north_tile(north_tiles[1], self.south1, ctx, model_config, stack_size=stack_size, link_with=link_with)

        self.memtiles = memtiles
        self.slots = [mt.add_kvbfp(f"g{cu}", KVBFP_BLOCK_BYTES) for cu, mt in enumerate(memtiles)]
        self.IT = shim_tile
        self.IT1 = shim_tile_1

    def route(self):
        (m0, m1), (s0, s1) = self.memtiles, self.slots
        connect_port(self.IT.MM2S[0], m0.K_in(s0), pkt_id=12, keep_pkt_header=False)
        connect_port(self.IT.MM2S[1], m0.V_in(s0), pkt_id=12, keep_pkt_header=False)
        connect_port(self.IT1.MM2S[0], m1.K_in(s1), pkt_id=16, keep_pkt_header=False)
        connect_port(self.IT1.MM2S[1], m1.V_in(s1), pkt_id=16, keep_pkt_header=False)
        connect_port(m0.K_out(s0), self.south0.KV_in)
        connect_port(m0.V_out(s0), self.north0.KV_in)
        connect_port(m1.K_out(s1), self.south1.KV_in)
        connect_port(m1.V_out(s1), self.north1.KV_in)

    @property
    def Q0_in(self):
        return self.south0.Q_in

    @property
    def O0_out(self):
        return self.north0.O_out

    @property
    def Q1_in(self):
        return self.south1.Q_in

    @property
    def O1_out(self):
        return self.north1.O_out
