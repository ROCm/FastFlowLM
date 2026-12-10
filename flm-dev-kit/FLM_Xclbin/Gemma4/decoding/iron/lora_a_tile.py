# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.model_config import ModelConfig
from aie.extras.dialects.ext.arith import constant
import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_
from ml_dtypes import bfloat16

from utils import mlir_context, tile_with_location, lock_acquire, lock_release, comment_print
from utils import AIE_CT_IP


class lora_a_tile(AIE_CT_IP):
    """Dual-tile LoRA A*x projector: primary (south CT24) forwards x and broadcasts merged latent;
    helper (north CT34) computes the upper half of rank blocks into primary's shared_latent buffer."""

    def __init__(
        self,
        tile: tile_with_location,
        ctx: mlir_context,
        model_config: ModelConfig,
        stack_size: int = 4 * 1024,
        link_with: str = "lora_a_tile.o",
        is_helper: bool = False,
        shared_latent_buf=None,
    ):
        super().__init__(tile, stack_size=stack_size, link_with=link_with)
        comment_print(f"Initializing lora_a_tile at ({tile.row}, {tile.col}), is_helper={is_helper}")

        self.is_helper = is_helper
        self.x_slice_size = model_config.x_slice_size
        # One rank_block (8) x one K slice (256) = 2048 bf16 (4096 bytes), matching adapter.bin.
        self.a_block_size = 8 * self.x_slice_size

        self.x_slice_ty = np.ndarray[(self.x_slice_size,), np.dtype[bfloat16]]
        self.a_block_ty = np.ndarray[(self.a_block_size,), np.dtype[bfloat16]]
        self.shared_latent_ty = np.ndarray[(64,), np.dtype[bfloat16]]

        self.CFG_BUFFER = ctx.buffer(
            f"RTP_LORA_A_CFG_{self.ct_row}_{self.ct_col}",
            tile,
            ctx.data_tys["RTP_ty"],
            use_write_rtp=True,
        )
        self.x_in_0 = ctx.buffer(tile=self.located_tile, dtype=self.x_slice_ty, name=f"lora_x_in_0_{self.ct_row}_{self.ct_col}")
        self.x_in_1 = ctx.buffer(tile=self.located_tile, dtype=self.x_slice_ty, name=f"lora_x_in_1_{self.ct_row}_{self.ct_col}")
        self.a_in_0 = ctx.buffer(tile=self.located_tile, dtype=self.a_block_ty, name=f"lora_a_in_0_{self.ct_row}_{self.ct_col}")
        self.a_in_1 = ctx.buffer(tile=self.located_tile, dtype=self.a_block_ty, name=f"lora_a_in_1_{self.ct_row}_{self.ct_col}")
        self.x_out_0 = ctx.buffer(tile=self.located_tile, dtype=self.x_slice_ty, name=f"lora_x_out_0_{self.ct_row}_{self.ct_col}")
        self.x_out_1 = ctx.buffer(tile=self.located_tile, dtype=self.x_slice_ty, name=f"lora_x_out_1_{self.ct_row}_{self.ct_col}")

        if not is_helper:
            self.shared_latent = ctx.buffer(tile=self.located_tile, dtype=self.shared_latent_ty, name=f"lora_shared_latent_{self.ct_row}_{self.ct_col}")
        else:
            assert shared_latent_buf is not None
            self.shared_latent = shared_latent_buf

        self.x_prod_lock = aie.lock(self.ct, lock_id=0, init=2)
        self.x_cons_lock = aie.lock(self.ct, lock_id=1, init=0)
        self.a_prod_lock = aie.lock(self.ct, lock_id=2, init=2)
        self.a_cons_lock = aie.lock(self.ct, lock_id=3, init=0)
        self.out_prod_lock = aie.lock(self.ct, lock_id=4, init=2)
        self.out_cons_lock = aie.lock(self.ct, lock_id=5, init=0)
        self.rtp_available_lock = aie.lock(self.ct, lock_id=6, init=0)
        if not is_helper:
            self.hi_prod_lock = aie.lock(self.ct, lock_id=7, init=1)
            self.hi_cons_lock = aie.lock(self.ct, lock_id=8, init=0)

        self.kernel_fn = ctx.func(
            "lora_a_main",
            [
                self.x_slice_ty,
                self.x_slice_ty,
                self.a_block_ty,
                self.a_block_ty,
                self.x_slice_ty,
                self.x_slice_ty,
                self.shared_latent_ty,
                ctx.RTP_ty,
                np.int32,
            ],
        )

        self.__call__()

    def __call__(self):
        @aie.core(self.ct, link_with=self.link_with, stack_size=self.stack_size)
        def core_body():
            for _ in range_(0xFFFFFFFF):
                self.kernel_fn(
                    self.x_in_0,
                    self.x_in_1,
                    self.a_in_0,
                    self.a_in_1,
                    self.x_out_0,
                    self.x_out_1,
                    self.shared_latent,
                    self.CFG_BUFFER,
                    constant(1 if self.is_helper else 0),
                )

        @aie.mem(self.ct)
        def mem_body(block):
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
            with block[1]:
                lock_acquire(self.x_prod_lock, 1)
                aie.dma_bd(self.x_in_0)
                lock_release(self.x_cons_lock, 1)
                aie.next_bd(block[2])
            with block[2]:
                lock_acquire(self.x_prod_lock, 1)
                aie.dma_bd(self.x_in_1)
                lock_release(self.x_cons_lock, 1)
                aie.next_bd(block[1])

            with block[3]:
                aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])
            with block[4]:
                lock_acquire(self.a_prod_lock, 1)
                aie.dma_bd(self.a_in_0)
                lock_release(self.a_cons_lock, 1)
                aie.next_bd(block[5])
            with block[5]:
                lock_acquire(self.a_prod_lock, 1)
                aie.dma_bd(self.a_in_1)
                lock_release(self.a_cons_lock, 1)
                aie.next_bd(block[4])

            if not self.is_helper:
                with block[6]:
                    aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[7], chain=block[9])
                with block[7]:
                    lock_acquire(self.out_cons_lock, 1)
                    aie.dma_bd(self.x_out_0)
                    lock_release(self.out_prod_lock, 1)
                    aie.next_bd(block[8])
                with block[8]:
                    lock_acquire(self.out_cons_lock, 1)
                    aie.dma_bd(self.x_out_1)
                    lock_release(self.out_prod_lock, 1)
                    aie.next_bd(block[7])
                with block[9]:
                    aie.EndOp()
            else:
                with block[6]:
                    aie.EndOp()

    @property
    def x_in(self):
        return self.S2MM[0]

    @property
    def a_in(self):
        return self.S2MM[1]

    @property
    def x_out(self):
        return self.MM2S[0]


class lora_a_combo:
    """Pairs south primary (CT24) and north helper (CT34) for 2-channel A streaming."""

    def __init__(self, south_tile: tile_with_location, north_tile: tile_with_location, ctx: mlir_context, model_config: ModelConfig, stack_size: int = 4 * 1024):
        self.primary = lora_a_tile(south_tile, ctx, model_config, stack_size=stack_size, is_helper=False)
        self.helper = lora_a_tile(
            north_tile, ctx, model_config, stack_size=stack_size, is_helper=True,
            shared_latent_buf=self.primary.shared_latent,
        )

    @property
    def x_in_lo(self):
        return self.primary.x_in

    @property
    def x_in_hi(self):
        return self.helper.x_in

    @property
    def a_in_lo(self):
        return self.primary.a_in

    @property
    def a_in_hi(self):
        return self.helper.a_in

    @property
    def x_out(self):
        return self.primary.x_out
