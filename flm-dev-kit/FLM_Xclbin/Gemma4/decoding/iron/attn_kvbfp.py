# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys
import os
from typing import Any, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.model_config import ModelConfig
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_

from constants import to_proj_x_in_pkt_id
from utils import (
    AIE_CT_IP,
    AIE_MT_IP,
    ShimTile,
    comment_print,
    connect_port,
    mlir_context,
    tile_with_location,
)
from attn import swa_attn_cu


KVBFP_BLOCK_BYTES = 8 * (512 + 8) * 2  # 8320 bytes per 8-token kvbfp block
KVBFP_BLOCK_BF16 = KVBFP_BLOCK_BYTES // 2  # 4160 bf16 elements


class kvbfp_south_tile(AIE_CT_IP):
    def __init__(
        self,
        tile: tile_with_location,
        ctx: mlir_context,
        model_config: ModelConfig,
        func_name: str,
        stack_size: int = 4096,
        link_with: str = "attn_kvbfp.o",
    ):
        super().__init__(tile, stack_size=stack_size, link_with=link_with)
        self.DH = model_config.DH
        self.NH = model_config.num_heads
        self.KVH = model_config.num_kv_heads
        self.BH = self.NH // self.KVH
        self.BC = self.DH // 8

        self.q_ty = np.ndarray[(self.NH * self.DH,), np.dtype[bfloat16]]
        self.kv_ty = np.ndarray[(KVBFP_BLOCK_BYTES,), np.dtype[np.uint8]]
        self.qa_ty = np.ndarray[(self.BC * 72,), np.dtype[np.uint8]]
        self.st_ty = np.ndarray[(32 + self.BC * 8 * self.BH,), np.dtype[np.float32]]
        self.RTP_ty = ctx.data_tys["RTP_ty"]

        self.fn = ctx.func(
            func_name,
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
        self.DH = model_config.DH
        self.NH = model_config.num_heads
        self.KVH = model_config.num_kv_heads
        self.BH = self.NH // self.KVH
        self.BC = self.DH // 8

        self.kv_ty = south.kv_ty
        self.qa_ty = south.qa_ty
        self.st_ty = south.st_ty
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
        self.L_buffer = ctx.buffer(
            f"RTP_L_attn_kvbfp_core_{self.ct_row}_{self.ct_col}",
            self.located_tile,
            self.RTP_ty,
            use_write_rtp=True,
        )

        if self.KVH == 1:
            self.pair_ty = np.ndarray[(32 + 512,), np.dtype[np.float32]]
            self.pair_0 = ctx.buffer(
                tile=self.located_tile,
                dtype=self.pair_ty,
                name=f"kvbfp_pair0_{self.ct_row}_{self.ct_col}",
            )
            self.pair_1 = ctx.buffer(
                tile=self.located_tile,
                dtype=self.pair_ty,
                name=f"kvbfp_pair1_{self.ct_row}_{self.ct_col}",
            )
            self.pair_prod_lock = aie.lock(self.ct, lock_id=0, init=2)
            self.pair_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
            self.fn = ctx.func(
                "attn_kvbfp_north_b",
                [
                    self.kv_ty,
                    self.kv_ty,
                    self.qa_ty,
                    self.st_ty,
                    self.st_ty,
                    self.pair_ty,
                    self.pair_ty,
                    self.RTP_ty,
                ],
            )
        else:
            self.pair_ty = np.ndarray[(self.BH * self.DH,), np.dtype[bfloat16]]
            self.pair_0 = ctx.buffer(
                tile=self.located_tile,
                dtype=self.pair_ty,
                name=f"kvbfp_pair0_{self.ct_row}_{self.ct_col}",
            )
            self.pair_1 = None
            self.pair_prod_lock = aie.lock(self.ct, lock_id=0, init=1)
            self.pair_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
            self.fn = ctx.func(
                "attn_kvbfp_north_b",
                [
                    self.kv_ty,
                    self.kv_ty,
                    self.qa_ty,
                    self.st_ty,
                    self.st_ty,
                    self.pair_ty,
                    self.RTP_ty,
                ],
            )

        self.kv_prod_lock = aie.lock(self.ct, lock_id=2, init=2)
        self.kv_cons_lock = aie.lock(self.ct, lock_id=3, init=0)

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                if self.KVH == 1:
                    self.fn(
                        self.kv_0,
                        self.kv_1,
                        self.south.qa_shared,
                        self.south.st_shared,
                        self.state_buf,
                        self.pair_0,
                        self.pair_1,
                        self.L_buffer,
                    )
                else:
                    self.fn(
                        self.kv_0,
                        self.kv_1,
                        self.south.qa_shared,
                        self.south.st_shared,
                        self.state_buf,
                        self.pair_0,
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
                    chain=block[6],
                )
            if self.KVH == 1:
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
            else:
                with block[4]:
                    aie.use_lock(self.pair_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.pair_0)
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
        self.NH = model_config.num_heads
        self.KVH = model_config.num_kv_heads
        self.BH = self.NH // self.KVH
        self.BC = self.DH // 8
        self.O_REPEATS = model_config.D // (model_config.q4nx_row_block_size * 16)

        self.kv_ty = south.kv_ty
        self.qa_ty = south.qa_ty
        self.st_ty = south.st_ty
        self.o_ty = np.ndarray[(self.NH * self.DH,), np.dtype[bfloat16]]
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
        self.o_buffer = ctx.buffer(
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

        self.o_prod_lock = aie.lock(self.ct, lock_id=0, init=self.O_REPEATS)
        self.o_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
        self.kv_prod_lock = aie.lock(self.ct, lock_id=2, init=2)
        self.kv_cons_lock = aie.lock(self.ct, lock_id=3, init=0)

        if self.KVH == 1:
            self.pair_ty = np.ndarray[(32 + 512,), np.dtype[np.float32]]
            self.pair_0 = ctx.buffer(
                tile=self.located_tile,
                dtype=self.pair_ty,
                name=f"kvbfp_pair0_{self.ct_row}_{self.ct_col}",
            )
            self.pair_1 = ctx.buffer(
                tile=self.located_tile,
                dtype=self.pair_ty,
                name=f"kvbfp_pair1_{self.ct_row}_{self.ct_col}",
            )
            self.pair_prod_lock = aie.lock(self.ct, lock_id=4, init=2)
            self.pair_cons_lock = aie.lock(self.ct, lock_id=5, init=0)
            self.fn = ctx.func(
                "attn_kvbfp_north_a",
                [
                    self.kv_ty,
                    self.kv_ty,
                    self.qa_ty,
                    self.st_ty,
                    self.st_ty,
                    self.pair_ty,
                    self.pair_ty,
                    self.o_ty,
                    self.RTP_ty,
                ],
            )
        else:
            self.pair_ty = np.ndarray[(self.BH * self.DH,), np.dtype[bfloat16]]
            self.pair_0 = ctx.buffer(
                tile=self.located_tile,
                dtype=self.pair_ty,
                name=f"kvbfp_pair0_{self.ct_row}_{self.ct_col}",
            )
            self.pair_1 = None
            self.pair_prod_lock = aie.lock(self.ct, lock_id=4, init=1)
            self.pair_cons_lock = aie.lock(self.ct, lock_id=5, init=0)
            self.fn = ctx.func(
                "attn_kvbfp_north_a",
                [
                    self.kv_ty,
                    self.kv_ty,
                    self.qa_ty,
                    self.st_ty,
                    self.st_ty,
                    self.pair_ty,
                    self.o_ty,
                    self.RTP_ty,
                ],
            )

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                if self.KVH == 1:
                    self.fn(
                        self.kv_0,
                        self.kv_1,
                        self.south.qa_shared,
                        self.south.st_shared,
                        self.state_buf,
                        self.pair_0,
                        self.pair_1,
                        self.o_buffer,
                        self.L_buffer,
                    )
                else:
                    self.fn(
                        self.kv_0,
                        self.kv_1,
                        self.south.qa_shared,
                        self.south.st_shared,
                        self.state_buf,
                        self.pair_0,
                        self.o_buffer,
                        self.L_buffer,
                    )

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(
                channel_dir=aie.DMAChannelDir.S2MM,
                channel_index=0,
                dest=block[1],
                chain=block[3],
            )
            if self.KVH == 1:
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
            else:
                with block[1]:
                    aie.use_lock(self.pair_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.pair_0)
                    aie.use_lock(self.pair_cons_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(
                    channel_dir=aie.DMAChannelDir.S2MM,
                    channel_index=1,
                    dest=block[4],
                    chain=block[6],
                )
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
                aie.dma_start(
                    channel_dir=aie.DMAChannelDir.MM2S,
                    channel_index=0,
                    dest=block[7],
                    chain=block[8],
                )
            with block[7]:
                aie.use_lock(self.o_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd_packet(0, to_proj_x_in_pkt_id.from_attn)
                aie.dma_bd(self.o_buffer)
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


class kvbfp_memtile_col2(AIE_MT_IP):
    """MemTile col 2: ch0/ch1 are 4-deep 8320B linear FIFOs for global kvbfp Pair A;
    ch2/ch3 are the unchanged SWA K/V transpose FIFOs."""

    def __init__(self, tile: tile_with_location, mctx: mlir_context, model_config: ModelConfig):
        super().__init__(tile)
        self.num_kv_heads = model_config.num_kv_heads
        self.num_kv_heads_per_round = model_config.kv_head_per_round
        self.SWA_DH = model_config.SWA_DH
        self.lc = model_config.lk

        self.kv_ty = np.ndarray[(KVBFP_BLOCK_BF16,), np.dtype[bfloat16]]
        self.swa_k_mem_ty = np.ndarray[(self.lc, self.num_kv_heads * self.SWA_DH), np.dtype[bfloat16]]
        self.swa_v_mem_ty = np.ndarray[(self.lc, self.num_kv_heads * self.SWA_DH), np.dtype[bfloat16]]

        self.kv0_bufs = [
            aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt0_b{i}_{self.mt_row}_{self.mt_col}")
            for i in range(4)
        ]
        self.kv1_bufs = [
            aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt1_b{i}_{self.mt_row}_{self.mt_col}")
            for i in range(4)
        ]

        self.swa_k_buffer_0 = aie.buffer(self.mt, self.swa_k_mem_ty, name=f"swa_k_mem_buffer_0_{self.mt_row}_{self.mt_col}")
        self.swa_k_buffer_1 = aie.buffer(self.mt, self.swa_k_mem_ty, name=f"swa_k_mem_buffer_1_{self.mt_row}_{self.mt_col}")
        self.swa_v_buffer_0 = aie.buffer(self.mt, self.swa_v_mem_ty, name=f"swa_v_mem_buffer_0_{self.mt_row}_{self.mt_col}")
        self.swa_v_buffer_1 = aie.buffer(self.mt, self.swa_v_mem_ty, name=f"swa_v_mem_buffer_1_{self.mt_row}_{self.mt_col}")

        self.kv0_prod_lock = aie.lock(self.mt, lock_id=0, init=4)
        self.kv0_cons_lock = aie.lock(self.mt, lock_id=1, init=0)
        self.kv1_prod_lock = aie.lock(self.mt, lock_id=3, init=4)
        self.kv1_cons_lock = aie.lock(self.mt, lock_id=4, init=0)

        self.swa_k_prod_lock = aie.lock(self.mt, lock_id=5, init=2)
        self.swa_k_cons_lock = aie.lock(self.mt, lock_id=6, init=0)
        self.swa_v_prod_lock = aie.lock(self.mt, lock_id=7, init=2)
        self.swa_v_cons_lock = aie.lock(self.mt, lock_id=8, init=0)

        self.swa_k_mem_row_size = self.num_kv_heads * self.SWA_DH
        self.swa_k_mem_cu_row_size = self.num_kv_heads_per_round * self.SWA_DH
        self.swa_k_order = [(self.swa_k_mem_cu_row_size // 8, 8), (16, self.swa_k_mem_row_size), (8, 1)]
        self.swa_k_len_per_cu = self.swa_k_mem_cu_row_size * self.lc

        self.swa_v_mem_row_size = self.num_kv_heads * self.SWA_DH
        self.swa_v_mem_cu_row_size = self.num_kv_heads_per_round * self.SWA_DH
        self.swa_v_order = [
            (self.lc // 8, self.lc // 2 * self.swa_v_mem_row_size),
            (self.swa_v_mem_cu_row_size // 8, 8),
            (8, self.swa_v_mem_row_size),
            (8, 1),
        ]
        self.swa_v_len_per_cu = self.swa_v_mem_cu_row_size * self.lc

        self.__call__()

    def __call__(self):
        @aie.memtile_dma(self.mt)
        def memtile_dma_body(block):
            # Channel 0: 4-deep kvbfp FIFO -> south_a
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[5])
            for i in range(4):
                with block[1 + i]:
                    aie.use_lock(self.kv0_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv0_bufs[i])
                    aie.use_lock(self.kv0_cons_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[1 + ((i + 1) % 4)])

            with block[5]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[6], chain=block[10])
            for i in range(4):
                with block[6 + i]:
                    aie.use_lock(self.kv0_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv0_bufs[i])
                    aie.use_lock(self.kv0_prod_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[6 + ((i + 1) % 4)])

            # Channel 1: 4-deep kvbfp FIFO -> north_a
            with block[10]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[11], chain=block[15])
            for i in range(4):
                with block[11 + i]:
                    aie.use_lock(self.kv1_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv1_bufs[i])
                    aie.use_lock(self.kv1_cons_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[11 + ((i + 1) % 4)])

            with block[15]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=1, dest=block[16], chain=block[24])
            for i in range(4):
                with block[16 + i]:
                    aie.use_lock(self.kv1_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv1_bufs[i])
                    aie.use_lock(self.kv1_prod_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[16 + ((i + 1) % 4)])

            # Channels 2 & 3: unchanged SWA K/V
            with block[24]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=2, dest=block[25], chain=block[27])
            with block[25]:
                aie.use_lock(self.swa_k_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_k_buffer_0)
                aie.use_lock(self.swa_k_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[26])
            with block[26]:
                aie.use_lock(self.swa_k_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_k_buffer_1)
                aie.use_lock(self.swa_k_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[25])

            with block[27]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=2, dest=block[28], chain=block[30])
            with block[28]:
                aie.use_lock(self.swa_k_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_k_buffer_0, offset=0, len=self.swa_k_len_per_cu, dimensions=self.swa_k_order)
                aie.use_lock(self.swa_k_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[29])
            with block[29]:
                aie.use_lock(self.swa_k_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_k_buffer_1, offset=0, len=self.swa_k_len_per_cu, dimensions=self.swa_k_order)
                aie.use_lock(self.swa_k_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[28])

            with block[30]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=3, dest=block[31], chain=block[33])
            with block[31]:
                aie.use_lock(self.swa_v_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_v_buffer_0)
                aie.use_lock(self.swa_v_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[32])
            with block[32]:
                aie.use_lock(self.swa_v_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_v_buffer_1)
                aie.use_lock(self.swa_v_cons_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[31])

            with block[33]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=3, dest=block[34], chain=block[36])
            with block[34]:
                aie.use_lock(self.swa_v_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_v_buffer_0, offset=0, len=self.swa_v_len_per_cu, dimensions=self.swa_v_order)
                aie.use_lock(self.swa_v_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[35])
            with block[35]:
                aie.use_lock(self.swa_v_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                aie.dma_bd(self.swa_v_buffer_1, offset=0, len=self.swa_v_len_per_cu, dimensions=self.swa_v_order)
                aie.use_lock(self.swa_v_prod_lock, aie.LockAction.Release, value=1)
                aie.next_bd(block[34])

            with block[36]:
                aie.EndOp()


class kvbfp_memtile_col4(AIE_MT_IP):
    """MemTile col 4: ch0/ch1 are 4-deep 8320B linear FIFOs for global kvbfp Pair B."""

    def __init__(self, tile: tile_with_location):
        super().__init__(tile)
        self.kv_ty = np.ndarray[(KVBFP_BLOCK_BF16,), np.dtype[bfloat16]]
        self.kv0_bufs = [
            aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt0_b{i}_{self.mt_row}_{self.mt_col}")
            for i in range(4)
        ]
        self.kv1_bufs = [
            aie.buffer(self.mt, self.kv_ty, name=f"kvbfp_mt1_b{i}_{self.mt_row}_{self.mt_col}")
            for i in range(4)
        ]
        self.kv0_prod_lock = aie.lock(self.mt, lock_id=0, init=4)
        self.kv0_cons_lock = aie.lock(self.mt, lock_id=1, init=0)
        self.kv1_prod_lock = aie.lock(self.mt, lock_id=2, init=4)
        self.kv1_cons_lock = aie.lock(self.mt, lock_id=3, init=0)
        self.__call__()

    def __call__(self):
        @aie.memtile_dma(self.mt)
        def memtile_dma_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[5])
            for i in range(4):
                with block[1 + i]:
                    aie.use_lock(self.kv0_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv0_bufs[i])
                    aie.use_lock(self.kv0_cons_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[1 + ((i + 1) % 4)])

            with block[5]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[6], chain=block[10])
            for i in range(4):
                with block[6 + i]:
                    aie.use_lock(self.kv0_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv0_bufs[i])
                    aie.use_lock(self.kv0_prod_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[6 + ((i + 1) % 4)])

            with block[10]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[11], chain=block[15])
            for i in range(4):
                with block[11 + i]:
                    aie.use_lock(self.kv1_prod_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv1_bufs[i])
                    aie.use_lock(self.kv1_cons_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[11 + ((i + 1) % 4)])

            with block[15]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=1, dest=block[16], chain=block[20])
            for i in range(4):
                with block[16 + i]:
                    aie.use_lock(self.kv1_cons_lock, aie.LockAction.AcquireGreaterEqual, value=1)
                    aie.dma_bd(self.kv1_bufs[i])
                    aie.use_lock(self.kv1_prod_lock, aie.LockAction.Release, value=1)
                    aie.next_bd(block[16 + ((i + 1) % 4)])

            with block[20]:
                aie.EndOp()


class attn_kvbfp_system:
    def __init__(
        self,
        pair_a_tiles: List[tile_with_location],
        pair_b_tiles: List[tile_with_location],
        swa_tiles: List[tile_with_location],
        mt2: tile_with_location,
        mt4: tile_with_location,
        it2: ShimTile,
        it3: ShimTile,
        model_config: ModelConfig,
        ctx: mlir_context,
        swa_qk_stack_size: int,
        swa_kv_stack_size: int,
        swa_qk_link_with: str,
        swa_kv_link_with: str,
    ):
        comment_print("Initializing 4-core fused kvbfp global attention + SWA column")
        self.south_a = kvbfp_south_tile(pair_a_tiles[0], ctx, model_config, "attn_kvbfp_south_a")
        self.north_a = kvbfp_north_a_tile(pair_a_tiles[1], self.south_a, ctx, model_config)
        self.south_b = kvbfp_south_tile(pair_b_tiles[0], ctx, model_config, "attn_kvbfp_south_b")
        self.north_b = kvbfp_north_b_tile(pair_b_tiles[1], self.south_b, ctx, model_config)

        self.sliding_swa_attn_cu = swa_attn_cu(
            attn_qk_tile=swa_tiles[0],
            attn_kv_tile=swa_tiles[1],
            model_config=model_config,
            ctx=ctx,
            qk_stack_size=swa_qk_stack_size,
            kv_stack_size=swa_kv_stack_size,
            qk_link_with=swa_qk_link_with,
            kv_link_with=swa_kv_link_with,
        )
        self.mt2 = kvbfp_memtile_col2(mt2, ctx, model_config)
        self.mt4 = kvbfp_memtile_col4(mt4)
        self.it2 = it2
        self.it3 = it3

    def route(self):
        # Global kvbfp 4 parallel shim -> MT -> CT streams (pkt_id = 12) + SWA streams (pkt_id = 13)
        connect_port(self.it2.MM2S[0], self.mt2.S2MM[0], pkt_id=12, keep_pkt_header=False)
        connect_port(self.it2.MM2S[0], self.mt2.S2MM[2], pkt_id=13, keep_pkt_header=False)
        connect_port(self.it2.MM2S[1], self.mt2.S2MM[1], pkt_id=12, keep_pkt_header=False)
        connect_port(self.it2.MM2S[1], self.mt2.S2MM[3], pkt_id=13, keep_pkt_header=False)

        connect_port(self.it3.MM2S[0], self.mt4.S2MM[0], pkt_id=12, keep_pkt_header=False)
        connect_port(self.it3.MM2S[1], self.mt4.S2MM[1], pkt_id=12, keep_pkt_header=False)

        connect_port(self.mt2.MM2S[0], self.south_a.KV_in)
        connect_port(self.mt2.MM2S[1], self.north_a.KV_in)
        connect_port(self.mt2.MM2S[2], self.sliding_swa_attn_cu.K_in)
        connect_port(self.mt2.MM2S[3], self.sliding_swa_attn_cu.V_in)

        connect_port(self.mt4.MM2S[0], self.south_b.KV_in)
        connect_port(self.mt4.MM2S[1], self.north_b.KV_in)

        # Inter-pair merge link: Pair B north -> Pair A north
        connect_port(self.north_b.PAIR_out, self.north_a.PAIR_in)

    @property
    def Q_in(self):
        return self.south_a.Q_in

    @property
    def Q_in_b(self):
        return self.south_b.Q_in

    @property
    def SWA_Q_in(self):
        return self.sliding_swa_attn_cu.Q_in

    @property
    def O_out(self):
        return self.north_a.O_out

    @property
    def SWA_O_out(self):
        return self.sliding_swa_attn_cu.O_out
