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
    AIE_MT_IP,
    ShimTile,
    comment_print,
    connect_port,
    mlir_context,
    tile_with_location,
)


KVBFP_BLOCK_BYTES = 8 * (512 + 8) * 2  # 8320 bytes per 8-token kvbfp block


class kvbfp_memtile(AIE_MT_IP):
    """Two-channel raw 8320-byte ping/pong passthrough memtile for kvbfp token slices."""

    def __init__(self, tile: tile_with_location, mctx: mlir_context):
        super().__init__(tile)
        self.kv_ty = np.ndarray[(KVBFP_BLOCK_BYTES,), np.dtype[np.uint8]]
        comment_print(f"Initializing kvbfp_memtile at ({self.mt_row}, {self.mt_col})")

        self.buf_0_0 = aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt0_0_{self.mt_row}_{self.mt_col}")
        self.buf_0_1 = aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt0_1_{self.mt_row}_{self.mt_col}")
        self.buf_1_0 = aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt1_0_{self.mt_row}_{self.mt_col}")
        self.buf_1_1 = aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt1_1_{self.mt_row}_{self.mt_col}")

        self.prod_0 = aie.lock(self.mt, lock_id=0, init=2)
        self.cons_0 = aie.lock(self.mt, lock_id=1, init=0)
        self.prod_1 = aie.lock(self.mt, lock_id=2, init=2)
        self.cons_1 = aie.lock(self.mt, lock_id=3, init=0)

        self.__call__()

    def __call__(self):
        @aie.memtile_dma(self.mt)
        def memtile_dma_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
            with block[1]:
                aie.use_lock(self.prod_0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_0_0)
                aie.use_lock(self.cons_0, aie.LockAction.Release, value=1)
                aie.next_bd(block[2])
            with block[2]:
                aie.use_lock(self.prod_0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_0_1)
                aie.use_lock(self.cons_0, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[4], chain=block[6])
            with block[4]:
                aie.use_lock(self.cons_0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_0_0)
                aie.use_lock(self.prod_0, aie.LockAction.Release, value=1)
                aie.next_bd(block[5])
            with block[5]:
                aie.use_lock(self.cons_0, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_0_1)
                aie.use_lock(self.prod_0, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])

            with block[6]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[7], chain=block[9])
            with block[7]:
                aie.use_lock(self.prod_1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_1_0)
                aie.use_lock(self.cons_1, aie.LockAction.Release, value=1)
                aie.next_bd(block[8])
            with block[8]:
                aie.use_lock(self.prod_1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_1_1)
                aie.use_lock(self.cons_1, aie.LockAction.Release, value=1)
                aie.next_bd(block[7])

            with block[9]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=1, dest=block[10], chain=block[12])
            with block[10]:
                aie.use_lock(self.cons_1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_1_0)
                aie.use_lock(self.prod_1, aie.LockAction.Release, value=1)
                aie.next_bd(block[11])
            with block[11]:
                aie.use_lock(self.cons_1, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.buf_1_1)
                aie.use_lock(self.prod_1, aie.LockAction.Release, value=1)
                aie.next_bd(block[10])

            with block[12]:
                aie.EndOp()

    @property
    def IN0(self):
        return self.S2MM[0]

    @property
    def IN1(self):
        return self.S2MM[1]

    @property
    def OUT0(self):
        return self.MM2S[0]

    @property
    def OUT1(self):
        return self.MM2S[1]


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
        self.BH = 8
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

        self.q_buf = ctx.buffer(tile=self.located_tile, dtype=self.q_ty, name=f"kvbfp_q_{self.ct_row}_{self.ct_col}")
        self.kv_0 = ctx.buffer(tile=self.located_tile, dtype=self.kv_ty, name=f"kvbfp_kv0_{self.ct_row}_{self.ct_col}")
        self.kv_1 = ctx.buffer(tile=self.located_tile, dtype=self.kv_ty, name=f"kvbfp_kv1_{self.ct_row}_{self.ct_col}")
        self.qa_shared = ctx.buffer(tile=self.located_tile, dtype=self.qa_ty, name=f"kvbfp_qa_{self.ct_row}_{self.ct_col}")
        self.st_shared = ctx.buffer(tile=self.located_tile, dtype=self.st_ty, name=f"kvbfp_st_{self.ct_row}_{self.ct_col}")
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
                self.fn(self.q_buf, self.kv_0, self.kv_1, self.qa_shared, self.st_shared, self.L_buffer)

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[2])
            with block[1]:
                aie.use_lock(self.q_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.q_buf)
                aie.use_lock(self.q_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])

            with block[2]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[3], chain=block[5])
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


class kvbfp_north_b_tile(AIE_CT_IP):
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
        self.kv_ty = south.kv_ty
        self.qa_ty = south.qa_ty
        self.st_ty = south.st_ty
        self.pair_ty = np.ndarray[(32 + 512,), np.dtype[np.float32]]
        self.RTP_ty = ctx.data_tys["RTP_ty"]
        self.south = south

        self.kv_0 = ctx.buffer(tile=self.located_tile, dtype=self.kv_ty, name=f"kvbfp_kv0_{self.ct_row}_{self.ct_col}")
        self.kv_1 = ctx.buffer(tile=self.located_tile, dtype=self.kv_ty, name=f"kvbfp_kv1_{self.ct_row}_{self.ct_col}")
        self.state_buf = ctx.buffer(tile=self.located_tile, dtype=self.st_ty, name=f"kvbfp_state_{self.ct_row}_{self.ct_col}")
        self.pair_0 = ctx.buffer(tile=self.located_tile, dtype=self.pair_ty, name=f"kvbfp_pair0_{self.ct_row}_{self.ct_col}")
        self.pair_1 = ctx.buffer(tile=self.located_tile, dtype=self.pair_ty, name=f"kvbfp_pair1_{self.ct_row}_{self.ct_col}")
        self.L_buffer = ctx.buffer(
            f"RTP_L_attn_kvbfp_core_{self.ct_row}_{self.ct_col}",
            self.located_tile,
            self.RTP_ty,
            use_write_rtp=True,
        )

        self.fn = ctx.func(
            "attn_kvbfp_north_b",
            [self.kv_ty, self.kv_ty, self.qa_ty, self.st_ty, self.st_ty, self.pair_ty, self.pair_ty, self.RTP_ty],
        )

        self.pair_prod_lock = aie.lock(self.ct, lock_id=0, init=2)
        self.pair_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
        self.kv_prod_lock = aie.lock(self.ct, lock_id=2, init=2)
        self.kv_cons_lock = aie.lock(self.ct, lock_id=3, init=0)

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(
                    self.kv_0, self.kv_1, self.south.qa_shared, self.south.st_shared,
                    self.state_buf, self.pair_0, self.pair_1, self.L_buffer,
                )

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[1], chain=block[3])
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
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[4], chain=block[6])
            with block[4]:
                aie.use_lock(self.pair_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.pair_0)
                aie.use_lock(self.pair_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[5])
            with block[5]:
                aie.use_lock(self.pair_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.pair_1)
                aie.use_lock(self.pair_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])
            with block[6]:
                aie.EndOp()

    @property
    def KV_in(self):
        return self.S2MM[1]

    @property
    def PAIR_out(self):
        return self.MM2S[0]


class kvbfp_north_a_tile(AIE_CT_IP):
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
        self.BH = 8
        self.O_REPEATS = model_config.D // (model_config.q4nx_row_block_size * 16)

        self.kv_ty = south.kv_ty
        self.qa_ty = south.qa_ty
        self.st_ty = south.st_ty
        self.pair_ty = np.ndarray[(32 + 512,), np.dtype[np.float32]]
        self.o_ty = np.ndarray[(self.BH * self.DH,), np.dtype[bfloat16]]
        self.RTP_ty = ctx.data_tys["RTP_ty"]
        self.south = south

        self.kv_0 = ctx.buffer(tile=self.located_tile, dtype=self.kv_ty, name=f"kvbfp_kv0_{self.ct_row}_{self.ct_col}")
        self.kv_1 = ctx.buffer(tile=self.located_tile, dtype=self.kv_ty, name=f"kvbfp_kv1_{self.ct_row}_{self.ct_col}")
        self.state_buf = ctx.buffer(tile=self.located_tile, dtype=self.st_ty, name=f"kvbfp_state_{self.ct_row}_{self.ct_col}")
        self.pair_0 = ctx.buffer(tile=self.located_tile, dtype=self.pair_ty, name=f"kvbfp_pair0_{self.ct_row}_{self.ct_col}")
        self.pair_1 = ctx.buffer(tile=self.located_tile, dtype=self.pair_ty, name=f"kvbfp_pair1_{self.ct_row}_{self.ct_col}")
        self.o_buf = ctx.buffer(tile=self.located_tile, dtype=self.o_ty, name=f"kvbfp_o_{self.ct_row}_{self.ct_col}")
        self.L_buffer = ctx.buffer(
            f"RTP_L_attn_kvbfp_core_{self.ct_row}_{self.ct_col}",
            self.located_tile,
            self.RTP_ty,
            use_write_rtp=True,
        )

        self.fn = ctx.func(
            "attn_kvbfp_north_a",
            [self.kv_ty, self.kv_ty, self.qa_ty, self.st_ty, self.st_ty, self.pair_ty, self.pair_ty, self.o_ty, self.RTP_ty],
        )

        self.o_prod_lock = aie.lock(self.ct, lock_id=0, init=self.O_REPEATS)
        self.o_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
        self.kv_prod_lock = aie.lock(self.ct, lock_id=2, init=2)
        self.kv_cons_lock = aie.lock(self.ct, lock_id=3, init=0)
        self.pair_prod_lock = aie.lock(self.ct, lock_id=4, init=2)
        self.pair_cons_lock = aie.lock(self.ct, lock_id=5, init=0)

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.fn(
                    self.kv_0, self.kv_1, self.south.qa_shared, self.south.st_shared,
                    self.state_buf, self.pair_0, self.pair_1, self.o_buf, self.L_buffer,
                )

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
            with block[1]:
                aie.use_lock(self.pair_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.pair_0)
                aie.use_lock(self.pair_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[2])
            with block[2]:
                aie.use_lock(self.pair_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.pair_1)
                aie.use_lock(self.pair_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])
            with block[4]:
                aie.use_lock(self.kv_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.kv_0)
                aie.use_lock(self.kv_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[5])
            with block[5]:
                aie.use_lock(self.kv_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.kv_1)
                aie.use_lock(self.kv_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[4])

            with block[6]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[7], chain=block[8])
            with block[7]:
                aie.use_lock(self.o_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.o_buf)
                aie.use_lock(self.o_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[7])
            with block[8]:
                aie.EndOp()

    @property
    def PAIR_in(self):
        return self.S2MM[0]

    @property
    def KV_in(self):
        return self.S2MM[1]

    @property
    def O_out(self):
        return self.MM2S[0]


class attn_kvbfp_columns:
    """Eight-core, four-shim-channel fused kvbfp global attention for Gemma4 12B.

    Column 2 (CT[0..3][2]) computes Q heads 0..7; column 5 (CT[0..3][5]) computes Q heads 8..15.
    Four parallel shim channels (IT[2] MM2S[0,1] via MT[2] and IT[5] MM2S[0,1] via MT[5])
    stream the 4 token-slice streams of KV head 0 and broadcast each slice to both columns.
    """

    def __init__(
        self,
        col0_tiles: List[tile_with_location],
        col1_tiles: List[tile_with_location],
        memtile_0: tile_with_location,
        memtile_1: tile_with_location,
        shim_tile_0: ShimTile,
        shim_tile_1: ShimTile,
        model_config: ModelConfig,
        ctx: mlir_context,
        stack_size: int = 4096,
        link_with: str = "attn_kvbfp.o",
    ):
        comment_print("Initializing attn_kvbfp_columns (8 cores across cols 2 & 5, 4 shim channels)")
        assert model_config.num_kv_heads == 1 and model_config.num_heads == 16

        # Column 2: Q heads 0..7
        self.c0_s0 = kvbfp_south_tile(col0_tiles[0], ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.c0_na = kvbfp_north_a_tile(col0_tiles[1], self.c0_s0, ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.c0_s1 = kvbfp_south_tile(col0_tiles[2], ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.c0_nb = kvbfp_north_b_tile(col0_tiles[3], self.c0_s1, ctx, model_config, stack_size=stack_size, link_with=link_with)

        # Column 5: Q heads 8..15
        self.c1_s0 = kvbfp_south_tile(col1_tiles[0], ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.c1_na = kvbfp_north_a_tile(col1_tiles[1], self.c1_s0, ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.c1_s1 = kvbfp_south_tile(col1_tiles[2], ctx, model_config, stack_size=stack_size, link_with=link_with)
        self.c1_nb = kvbfp_north_b_tile(col1_tiles[3], self.c1_s1, ctx, model_config, stack_size=stack_size, link_with=link_with)

        self.mt0 = kvbfp_memtile(memtile_0, ctx)
        self.mt1 = kvbfp_memtile(memtile_1, ctx)
        self.it0 = shim_tile_0
        self.it1 = shim_tile_1

    def route(self, q0_src, q1_src):
        # Broadcast Q0 (heads 0..7) to both south tiles in col 2, Q1 (heads 8..15) to both in col 5
        connect_port(q0_src, self.c0_s0.Q_in)
        connect_port(q0_src, self.c0_s1.Q_in)
        connect_port(q1_src, self.c1_s0.Q_in)
        connect_port(q1_src, self.c1_s1.Q_in)

        # Intra-column partial merges: north_b -> north_a
        connect_port(self.c0_nb.PAIR_out, self.c0_na.PAIR_in)
        connect_port(self.c1_nb.PAIR_out, self.c1_na.PAIR_in)

        # 4 shim channels -> 2 memtiles -> broadcast to col 2 and col 5
        connect_port(self.it0.MM2S[0], self.mt0.IN0, pkt_id=12, keep_pkt_header=False)
        connect_port(self.it0.MM2S[1], self.mt0.IN1, pkt_id=12, keep_pkt_header=False)
        connect_port(self.it1.MM2S[0], self.mt1.IN0, pkt_id=12, keep_pkt_header=False)
        connect_port(self.it1.MM2S[1], self.mt1.IN1, pkt_id=12, keep_pkt_header=False)

        connect_port(self.mt0.OUT0, self.c0_s0.KV_in)
        connect_port(self.mt0.OUT0, self.c1_s0.KV_in)
        connect_port(self.mt0.OUT1, self.c0_na.KV_in)
        connect_port(self.mt0.OUT1, self.c1_na.KV_in)
        connect_port(self.mt1.OUT0, self.c0_s1.KV_in)
        connect_port(self.mt1.OUT0, self.c1_s1.KV_in)
        connect_port(self.mt1.OUT1, self.c0_nb.KV_in)
        connect_port(self.mt1.OUT1, self.c1_nb.KV_in)

    @property
    def O0_out(self):
        return self.c0_na.O_out

    @property
    def O1_out(self):
        return self.c1_na.O_out
